import pytest
import torch

from moe_offload.train.replay import CacheReplay, expert_counts, reference_replay


def random_topk(num_layers, num_tokens, num_experts, top_k, generator):
    """Distinct experts per token, like a real router's top-k."""
    scores = torch.rand(num_layers, num_tokens, num_experts, generator=generator)
    return scores.topk(top_k, dim=-1).indices


def test_expert_counts():
    topk = torch.tensor([[[0, 2], [2, 3]]])  # 1 layer, 2 tokens, top-2
    assert expert_counts(topk, 5).tolist() == [[1, 0, 2, 1, 0]]


@pytest.mark.parametrize("policy", ["lru", "lfu"])
@pytest.mark.parametrize("capacity", [3, 6, 16])
@pytest.mark.parametrize("carry", [True, False])
def test_matches_expert_residency(policy, capacity, carry):
    g = torch.Generator().manual_seed(capacity)
    num_layers, num_experts, top_k = 3, 16, 4
    sequences = [
        (random_topk(num_layers, p, num_experts, top_k, g), random_topk(num_layers, a, num_experts, top_k, g))
        for p, a in [(5, 20), (1, 7), (9, 30)]
    ]
    replay = CacheReplay(num_layers, num_experts, capacity, policy=policy, carry=carry)
    got = []
    for prompt, answer in sequences:
        result = replay.replay(prompt, answer, replay.start_state())
        replay.commit(result)
        got.append(result.masks)

    if carry:
        expected = reference_replay(sequences, num_experts, capacity, policy)
    else:
        expected = [reference_replay([seq], num_experts, capacity, policy)[0] for seq in sequences]
    for g_masks, e_masks in zip(got, expected):
        assert torch.equal(g_masks, e_masks)


def test_masks_and_misses_semantics():
    # 1 layer, 4 experts, capacity 2; prompt uses {0, 1}, answer tokens use {2}, {0}, {3}
    replay = CacheReplay(1, 4, capacity=2, carry=False)
    prompt = torch.tensor([[[0], [1]]])
    answer = torch.tensor([[[2], [0], [3]]])
    result = replay.replay(prompt, answer, replay.start_state())
    resident = [set(m.nonzero().flatten().tolist()) for m in result.masks[0]]
    assert resident[:2] == [set(), set()]  # prompt tokens see the cache before prefill
    assert resident[2] == {0, 1}  # first answer token sees what prefill loaded
    assert resident[3] == {0, 2}  # LRU evicted 1 for 2
    assert resident[4] == {0, 2}
    assert result.prompt_misses.tolist() == [2]
    assert result.answer_misses.tolist() == [[1, 0, 1]]
    assert len(set(result.final.resident[0].nonzero().flatten().tolist())) == 2


def test_carry_and_start_state_are_not_modified():
    g = torch.Generator().manual_seed(0)
    replay = CacheReplay(2, 8, capacity=3, carry=True)
    seq = (random_topk(2, 4, 8, 2, g), random_topk(2, 6, 8, 2, g))
    start = replay.start_state()
    first = replay.replay(*seq, start)
    assert not start.resident.any()  # replay works on a copy
    assert not replay.state.resident.any()  # nothing carried until commit
    replay.commit(first)
    assert torch.equal(replay.start_state().resident, first.final.resident)
    # replaying from the same start gives the same masks (used for the mask iterations)
    assert torch.equal(replay.replay(*seq, start).masks, first.masks)
