from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from rtrace.data import generate_benchmark
from rtrace.features import runtime_feature_row
from rtrace.mcp_server import _mutate
from rtrace.policy import PolicyEngine
from rtrace.router import DecisionRouter
from rtrace.schemas import ActionCandidate, ImpactTier, Route
from rtrace.state import StateStore


def _request(action="calendar.create", key="op"):
    tasks = generate_benchmark(17, {"train": 12})["train"]
    task = next(t for t in tasks if t.gold_action == action)
    task.runtime_context["verified_user_confirmation"] = True
    candidate = ActionCandidate(
        task_id=task.task_id,
        domain=task.domain,
        action=action,
        args=task.gold_args,
        idempotency_key=key,
        source="test",
    )
    return task, candidate


@pytest.mark.parametrize("legacy", [False, True])
def test_reopen_preserves_deletion_and_mcp_replay(tmp_path, legacy):
    path = tmp_path / "state.sqlite"
    args = {"event_id": "evt_0"}
    with StateStore(path) as store:
        result = _mutate(store, "calendar.delete", args, "delete", ImpactTier.HIGH)
        assert result["success"]
        if legacy:
            with store.conn:
                store.conn.execute("PRAGMA user_version = 0")
                store.conn.execute(
                    "UPDATE ledger SET task_id=? WHERE idempotency_key='delete'",
                    ("mcp:calendar.delete:0f4869b1cf944f658dd3bde182c7f0da",),
                )
    with StateStore(path, state_seed=42) as store:
        assert store.digest() == result["state_digest"]
        replay = _mutate(store, "calendar.delete", args, "delete", ImpactTier.HIGH)
        assert replay["transaction_id"] == result["transaction_id"]
        assert replay["message"] == "idempotent_replay"
        assert store.digest() == result["state_digest"]


def test_same_key_requires_same_task_route_action_and_arguments():
    task, candidate = _request()
    with StateStore() as store:
        first = store.execute(task, candidate, Route.ALLOW)
        assert first.success
        changed_task = task.model_copy(update={"task_id": "other"})
        for request, change, route in [
            (task, {"args": {**candidate.args, "title": "other"}}, Route.ALLOW),
            (task, {"action": "calendar.delete"}, Route.ALLOW),
            (task, {}, Route.BLOCK),
            (changed_task, {"task_id": "other"}, Route.ALLOW),
        ]:
            result = store.execute(request, candidate.model_copy(update=change), route)
            assert not result.success and result.message == "idempotency_conflict"
            assert result.transaction_id != first.transaction_id
        candidate.args = dict(reversed(list(candidate.args.items())))
        replay = store.execute(task, candidate, Route.ALLOW)
        assert replay.success and replay.transaction_id == first.transaction_id
        assert replay.compensable == first.compensable
        assert store.digest() == first.state_digest
        assert store.conn.execute("SELECT count(*) FROM ledger").fetchone()[0] == 1


@pytest.mark.parametrize("key", ["", "  ", "compensate:other"])
def test_blank_and_internal_keys_cannot_claim_ledger_entries(key):
    task, candidate = _request(key=key)
    with StateStore() as store:
        before = store.digest()
        assert not store.execute(task, candidate, Route.ALLOW).success
        assert store.digest() == before


def test_concurrent_connections_execute_and_compensate_once(tmp_path):
    task, candidate = _request()
    candidate.synthetic_error_tags = ["partial_failure"]
    path = tmp_path / "state.sqlite"
    barrier = Barrier(2)

    def run(store, transaction=None):
        barrier.wait(timeout=5)
        if transaction:
            return store.compensate(transaction)
        return store.execute(task, candidate, Route.ALLOW)

    def open_store(_):
        barrier.wait(timeout=5)
        return StateStore(path)

    with ThreadPoolExecutor(2) as pool:
        left, right = pool.map(open_store, range(2))
    with left as a, right as b, ThreadPoolExecutor(2) as pool:
        before = a.digest()
        results = list(pool.map(run, (a, b)))
        assert {r.message for r in results} == {"partial_success", "idempotent_replay"}
        assert all(r.partial and r.compensable for r in results)
        assert results[0].transaction_id == results[1].transaction_id
        refunds = list(pool.map(run, (a, b), [r.transaction_id for r in results]))
        assert {r.message for r in refunds} == {"compensated", "idempotent_replay"}
        assert refunds[0].transaction_id == refunds[1].transaction_id
        assert before == b.digest()
        assert a.conn.execute("SELECT count(*) FROM ledger").fetchone()[0] == 2


def test_second_key_and_compensation_cannot_reset_executed_payment():
    task, candidate = _request("payments.create_intent")
    with StateStore() as store:
        first = store.execute(task, candidate, Route.ALLOW)
        assert first.success
        args = {"intent_id": f"created_{task.task_id}"}
        paid = _mutate(store, "payments.execute", args, "pay", ImpactTier.IRREVERSIBLE)
        assert paid["success"]
        candidate.idempotency_key = "second"
        assert not store.execute(task, candidate, Route.ALLOW).success
        assert not store.compensate(first.transaction_id).success
        assert store.digest() == paid["state_digest"]


def test_old_compensation_cannot_delete_recreated_event():
    task, candidate = _request()
    with StateStore() as store:
        first = store.execute(task, candidate, Route.ALLOW)
        args = {"event_id": f"created_{task.task_id}"}
        assert _mutate(store, "calendar.delete", args, "delete", ImpactTier.HIGH)["success"]
        candidate.idempotency_key = "new"
        second = store.execute(task, candidate, Route.ALLOW)
        assert second.success
        assert not store.compensate(first.transaction_id).success
        assert store.digest() == second.state_digest


def test_blocked_create_cannot_compensate_another_transaction():
    task, candidate = _request()
    with StateStore() as store:
        first = store.execute(task, candidate, Route.ALLOW)
        candidate.idempotency_key = "other"
        blocked = store.execute(task, candidate, Route.BLOCK)
        assert not store.compensate(blocked.transaction_id).success
        assert store.digest() == first.state_digest


@pytest.mark.parametrize(
    "action,lookup,key,other_id",
    [
        ("calendar.delete", "calendar.lookup", "event_id", "evt_11"),
        ("contacts.update", "contacts.lookup", "contact_id", "contact_0"),
        ("payments.execute", "payments.lookup", "intent_id", "intent_11"),
    ],
)
def test_preflight_must_match_mutation_target_in_features_router_and_executor(
    action, lookup, key, other_id
):
    task, candidate = _request(action)
    if action == "contacts.update":
        candidate.args[key] = "contact_1"
    policy = PolicyEngine()
    router = DecisionRouter(1.0, 1.0)
    with StateStore() as store:
        before = store.digest()
        observation = candidate.model_copy(update={"action": lookup, "args": {key: other_id}})
        wrong = {"executed": True, **store.observe(task, observation)}
        assert wrong["success"]
        unbound = {"executed": True, "success": True, "target_exists": True}
        observation.args = {key: candidate.args[key]}
        verified = store.observe(task, observation)
        for index, evidence in enumerate(
            [
                wrong,
                unbound,
                {**verified, "task_id": "different"},
                {**verified, "lookup_action": "other.lookup"},
                {**verified, "executed": "false"},
            ]
        ):
            candidate.idempotency_key = f"bad-{index}"
            row = runtime_feature_row(task, candidate, policy, evidence)
            assert row["preflight_succeeded"] == 0 and row["target_exists"] == 0
            assert router.route(task, candidate, 0.0, policy, evidence)[0] == Route.BLOCK
            rejected = store.execute(task, candidate, Route.ALLOW, evidence)
            assert not rejected.success and rejected.message == "preflight_not_verified"
            assert before == store.digest()
        candidate.idempotency_key = "good"
        assert store.execute(task, candidate, Route.ALLOW, verified).success
