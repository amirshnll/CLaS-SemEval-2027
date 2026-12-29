import torch

from steering.controller import Actuator, Controller
from steering.features import Protection
from steering.policy import Action, Alternatives, LanguageProbe, Policy


class TestController:
    @staticmethod
    def actuator() -> Actuator:
        directions = torch.tensor(
            [[0.0, 0.0], [3.0, 4.0], [1.0, 2.0], [1.0, 3.0]]
        )
        return Actuator(
            Alternatives(
                directions, LanguageProbe(torch.tensor([0.0, 1.0]), 0.0), 5.0
            ),
            Protection(torch.tensor([[1.0, 0.0]])),
        )

    def test_all_actions_preserve_protected_axis(self) -> None:
        change = self.actuator().changes(
            torch.tensor([[1.0, -1.0], [2.0, 2.0]])
        )
        assert not change[:, :, 0].any()
        assert change[0, Action.DIFFMEAN, 1] > change[1, Action.DIFFMEAN, 1]
        assert not change[1, Action.LISECO].any()

    def test_adaptive_actions_follow_estimated_gain(self) -> None:
        actuator = self.actuator()
        x = torch.tensor([[1.0, -1.0], [2.0, 1.0]])
        features = actuator.features(x, 0)
        gain = torch.zeros(2, len(Action))
        gain[0, Action.DIFFMEAN] = 1
        gain[1, Action.DIFFMEAN] = -1
        policy = Policy.fit(features, torch.tensor([1.0, 0.0]), gain)
        control = Controller(actuator, policy)
        delta = control(x)
        assert delta[0, 1] > 0 and not delta[1].any()
        assert control.counts() == {
            "none": 1,
            "diffmean": 1,
            "lape": 0,
            "head": 0,
            "liseco": 0,
        }

    def test_forced_baseline_never_modifies_original_tensor(self) -> None:
        x = torch.tensor([[0.0, -1.0]])
        controller = Controller(self.actuator(), None, Action.NONE)
        assert not controller(x).any()
        assert x.tolist() == [[0.0, -1.0]]
