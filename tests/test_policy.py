import torch

from steering.policy import Action, Alternatives, LanguageProbe, Policy


class TestInterventions:
    def test_minimum_shift_stops_at_boundary(self) -> None:
        probe = LanguageProbe(torch.tensor([1.0, 0.0]), 0.0)
        x = torch.tensor([[-2.0, 4.0], [2.0, 4.0]])
        options = Alternatives(torch.eye(2).repeat(2, 1), probe, 5.0)
        updates = options.updates(x)
        assert torch.allclose(
            updates[:, Action.LISECO], torch.tensor([[3.0, 0.0], [0.0, 0.0]])
        )
        assert not updates[:, Action.NONE].any()

    def test_probe_separates_held_out_examples(self) -> None:
        probe = LanguageProbe.fit(
            torch.tensor([[-2.0, 1.0], [-3.0, 0.0]]),
            torch.tensor([[3.0, 0.0], [2.0, 1.0]]),
        )
        assert probe.margin(
            torch.tensor([[2.0, 1.0], [-2.0, 1.0]])
        ).sign().tolist() == [1.0, -1.0]

    def test_one_update_per_action(self) -> None:
        updates = Alternatives(
            torch.eye(2).repeat(2, 1),
            LanguageProbe(torch.tensor([1.0, 0.0]), 0.0),
            3.0,
        ).updates(torch.zeros(1, 2))
        assert updates.shape == (1, len(Action), 2)


class TestPolicy:
    def test_rejects_harmful_interventions_and_learns_future_drift(
        self,
    ) -> None:
        x = torch.tensor([[-1.0, 0.0], [1.0, 0.0]]).repeat(8, 1)
        drift = (x[:, 0] < 0).float()
        gain = -torch.ones(len(x), len(Action))
        gain[:, Action.NONE] = 0
        gain[:, Action.LAPE] = -x[:, 0]
        policy = Policy.fit(x, drift, gain)
        assert policy.risk(x[:2])[0] > policy.risk(x[:2])[1]
        assert policy.choose(x[:2]).tolist() == [Action.LAPE, Action.NONE]

    def test_no_intervention_on_ties(self) -> None:
        x = torch.ones(5, 2)
        assert (
            not Policy.fit(x, torch.ones(5), torch.zeros(5, len(Action)))
            .choose(x)
            .any()
        )
