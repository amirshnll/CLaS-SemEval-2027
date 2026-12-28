from dataclasses import dataclass, field

from steering.joint_policy import FluencyPolicy
from steering.semantic_policy import SemanticPolicy


@dataclass(frozen=True)
class Refinement:
    fluency: FluencyPolicy = field(default_factory=FluencyPolicy)
    semantic: SemanticPolicy = field(default_factory=SemanticPolicy)

    @classmethod
    def read(cls, record: object) -> "Refinement | None":
        if record is None:
            return None
        if (
            not isinstance(record, dict)
            or set(record) != {"fluency", "semantic"}
            or not isinstance(record["fluency"], dict)
            or not isinstance(record["semantic"], dict)
        ):
            raise ValueError("Invalid adaptive refinement")
        try:
            return cls(
                FluencyPolicy(**record["fluency"]), SemanticPolicy(**record["semantic"])
            )
        except TypeError as error:
            raise ValueError("Invalid adaptive refinement") from error
