"""
force.py
--------
Granular force flags for re-running specific pipeline stages.

Stages (in order):
  download → extract outer → extract inner → compile → graph → label

Each flag only forces its own stage; earlier stages still run when needed
but reuse existing artifacts unless their force flag is also set.

``--force-relabel`` alone (no other force flags) skips download, extract,
compile, and graph; it only re-attaches labels to existing ``.json`` graphs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ForceOptions:
    download: bool = False
    extract_inner: bool = False
    compile: bool = False
    graph: bool = False
    label: bool = False

    @property
    def any(self) -> bool:
        return any(
            (self.download, self.extract_inner, self.compile, self.graph, self.label)
        )

    @property
    def any_project(self) -> bool:
        return any((self.extract_inner, self.compile, self.graph, self.label))

    @property
    def relabel_only(self) -> bool:
        """Re-attach labels to existing graphs; skip download/compile/graph."""
        return self.label and not (
            self.download,
            self.extract_inner,
            self.compile,
            self.graph,
        )

    @classmethod
    def all(cls) -> ForceOptions:
        return cls(
            download=True,
            extract_inner=True,
            compile=True,
            graph=True,
            label=True,
        )

    @classmethod
    def from_cli(
        cls,
        *,
        force_all: bool = False,
        force_download: bool = False,
        force_extract_inner: bool = False,
        force_recompile: bool = False,
        force_regraph: bool = False,
        force_relabel: bool = False,
    ) -> ForceOptions:
        if force_all:
            return cls.all()
        return cls(
            download=force_download,
            extract_inner=force_extract_inner,
            compile=force_recompile,
            graph=force_regraph,
            label=force_relabel,
        )

    def validate(self) -> None:
        """Reserved for future CLI constraint checks."""
        return
