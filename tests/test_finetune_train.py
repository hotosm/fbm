import torch

from finetune.train import Checkpoints, distance_to_base, trained_parameters, validation_due
from training.hot_worker.model import Decoder


def test_only_head_changes_and_penalty_pulls_it_toward_the_original() -> None:
    decoder = Decoder(dim=32, hidden=32, fine=1, normalise=True)
    before = {name: value.clone() for name, value in decoder.state_dict().items()}
    parameters, base = trained_parameters(decoder)
    assert all(parameter.requires_grad == name.startswith("head.") for name, parameter in decoder.named_parameters())
    assert distance_to_base(parameters, base).item() == 0

    with torch.no_grad():
        for parameter in parameters:
            parameter.add_(0.5)
    distance = distance_to_base(parameters, base)
    assert distance.item() > 0
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    distance.backward()  # pyright: ignore[reportUnknownMemberType]  # torch's Tensor.backward stub is partly unknown
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch's Optimizer.step stub is partly unknown

    assert distance_to_base(parameters, base).item() < distance.item()
    assert all(torch.equal(value, before[name]) for name, value in decoder.state_dict().items() if not name.startswith("head."))
    assert all(
        torch.equal(original, before[f"head.{name}"]) for (name, _), original in zip(decoder.head.named_parameters(), base, strict=True)
    )


def test_early_checkpoints_are_selected_and_patience_counts_regular_checks() -> None:
    assert [step for step in range(1, 51) if validation_due(step)] == [1, 2, 5, 10, 25, 50]
    decoder = Decoder(dim=32, hidden=32, fine=1)
    checkpoints = Checkpoints()
    chosen = 0
    for step, value in [(0, 3.0), (1, 2.0), (2, 1.5), (5, 1.0), (10, 1.1), (25, 1.0), (50, 1.2), (75, 1.3), (100, 1.4)]:
        with torch.no_grad():
            decoder.head.weight.fill_(step)
        chosen = checkpoints.add(step, value, decoder)
        assert checkpoints.should_stop(step, chosen) == (step == 100)
    assert chosen == 5  # the tie at step 25 keeps the earlier checkpoint
    assert checkpoints.best is not None
    decoder.load_state_dict(checkpoints.best)
    assert torch.all(decoder.head.weight == 5)


def test_step_zero_remains_a_candidate() -> None:
    decoder = Decoder(dim=32, hidden=32, fine=1)
    checkpoints = Checkpoints()
    checkpoints.add(0, 1.0, decoder)
    assert checkpoints.add(1, 2.0, decoder) == 0
