from dataclasses import dataclass, field



@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    steps: int
    min_freeze_step: int
    reus_label_steps: tuple
    ig_label_steps: tuple
    exact_label_steps: tuple
    ig_nodes: int
    shared_tail_rows: int
    shared_random_rows: int
    ig_label_docs: dict
    exact_label_docs: dict
    exact_rows_tail_random_nonshared: dict
    batch_size: dict
    reus_shared_rows_weighted_by_choices: bool
    shared_context_tasks: tuple = field(default=())
    target_eps: dict = field(default_factory=dict)

    @property
    def ig_alphas(self):
        return tuple((2 * k + 1) / (2 * self.ig_nodes) for k in range(self.ig_nodes))

    def label_steps(self, kind):
        return {"reus": self.reus_label_steps, "ig": self.ig_label_steps, "exact": self.exact_label_steps}[kind]

    def label_docs(self, kind, task):
        return {"reus": None, "ig": self.ig_label_docs[task], "exact": self.exact_label_docs[task]}[kind]
