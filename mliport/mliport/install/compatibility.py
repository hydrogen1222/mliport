# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Declarative compatibility matrix for mliport engines.

**Architecture profiles** describe GPU families (Maxwell, Pascal, …).
**CUDA channels** describe PyTorch wheel distribution families (cu126, cu128, …).
**Backend specs** describe each MLIP engine's upstream version, constraints,
and per-architecture profile (framework version, CUDA channel, verification
status).

Two concepts are deliberately separate:

* An architecture profile determines *which CUDA channel* is appropriate
  for a given GPU (e.g. Pascal → cu126 Legacy).
* The CUDA channel determines *which wheel URL* to use.
* The backend spec determines *which framework version* to install, and
  whether that combination has been smoke-tested by mliport.

Maintenance rule: when adding a new backend version or changing a torch/TF
pin, update this file.  The installer, ``mliport setup``, ``doctor``, and the
docs all derive their information from this single source of truth.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from packaging.specifiers import SpecifierSet

PROJECT_REQUIRES_PYTHON = SpecifierSet(">=3.10,<3.14")
#: Python versions mliport's installer may target.  Backend specs narrow this
#: list; the installer fails closed when a requested version is incompatible
#: with any requested backend.
SUPPORTED_PYTHON_VERSIONS: tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13")
# Fixed-version PyPI Requires-Python and published CPython wheel tags.
# Update together with framework pins; an unknown pin requires a new audit.
FRAMEWORK_PYTHON = {
    ("torch", "2.8.0"): SpecifierSet(">=3.9,<3.14"),
    ("torch", "2.10.0"): SpecifierSet(">=3.10,<3.15"),
    ("torch", "2.11.0"): SpecifierSet(">=3.10,<3.15"),
    # torch 2.3.1 is the last release with a wheel the deepmd-kit 3.0.0b3
    # pre-release was compiled against; it publishes cp38-cp312 only.
    ("torch", "2.3.1"): SpecifierSet(">=3.8,<3.13"),
    ("torch", "2.13.0"): SpecifierSet(">=3.10,<3.15"),
    ("tensorflow", "2.20.0"): SpecifierSet(">=3.9,<3.14"),
}

# ---------------------------------------------------------------------------
# Architecture profiles (GPU families)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchProfile:
    """One GPU architecture family.

    Attributes:
        name: Machine-readable key (``"pascal"``, ``"volta"`` …).
        label: Human-readable name (``"Pascal"``).
        cc_set: Explicit set of known compute capabilities in this family.
            Using an explicit set (rather than a continuous range) avoids
            misclassifying unknown future compute capabilities.
        experimental: If ``True``, mliport considers this GPU best-effort;
            the upstream frameworks may not ship official kernels for it.
    """

    name: str
    label: str
    cc_set: tuple[tuple[int, int], ...]
    experimental: bool = False


ARCH_PROFILES: dict[str, ArchProfile] = {
    "maxwell": ArchProfile(
        name="maxwell",
        label="Maxwell",
        cc_set=((5, 0), (5, 2)),
        experimental=True,
    ),
    "pascal": ArchProfile(
        name="pascal",
        label="Pascal",
        cc_set=((6, 0), (6, 1)),
    ),
    "volta": ArchProfile(
        name="volta",
        label="Volta",
        cc_set=((7, 0),),
    ),
    "turing": ArchProfile(
        name="turing",
        label="Turing",
        cc_set=((7, 5),),
    ),
    "ampere": ArchProfile(
        name="ampere",
        label="Ampere",
        cc_set=((8, 0), (8, 6)),
    ),
    "ada": ArchProfile(
        name="ada",
        label="Ada Lovelace",
        cc_set=((8, 9),),
    ),
    "hopper": ArchProfile(
        name="hopper",
        label="Hopper",
        cc_set=((9, 0),),
    ),
    # Blackwell: explicit known parts only.  Unknown future compute
    # capabilities (e.g. 11.x) are NOT auto-classified as Blackwell — they
    # should surface as "unknown / needs update" instead.
    "blackwell": ArchProfile(
        name="blackwell",
        label="Blackwell",
        cc_set=((10, 0), (12, 0)),
    ),
}


def classify_gpu(cc_major: int, cc_minor: int) -> ArchProfile | None:
    """Map a compute capability to its architecture profile.

    Returns ``None`` for unknown/unsupported compute capabilities (Kepler and
    older, or unknown future parts) rather than guessing.
    """
    cc = (cc_major, cc_minor)
    for profile in ARCH_PROFILES.values():
        if cc in profile.cc_set:
            return profile
    return None


# ---------------------------------------------------------------------------
# CUDA wheel channels (PyTorch distribution families)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CudaChannel:
    """One CUDA wheel distribution channel.

    Attributes:
        name: Machine-readable key (``"cu126"``, ``"cu128"`` …).
        label: Human-readable label (``"CUDA 12.6 (Legacy)"``).
        sm_min: Lowest SM the channel's kernels support (inclusive).
        sm_max: Highest SM the channel's kernels support (inclusive).
    """

    name: str
    label: str
    sm_min: tuple[int, int]
    sm_max: tuple[int, int]


CUDA_CHANNELS: dict[str, CudaChannel] = {
    # DPA-2 legacy runtime is pinned to torch 2.3.1+cu121; this wheel
    # carries SASS through Hopper but has no Blackwell kernel.
    "cu121": CudaChannel(
        name="cu121",
        label="CUDA 12.1 (DPA-2 legacy)",
        sm_min=(5, 0),
        sm_max=(9, 0),
    ),
    "cu126": CudaChannel(
        name="cu126",
        label="CUDA 12.6 (Legacy)",
        sm_min=(5, 0),
        sm_max=(9, 0),
    ),
    "cu128": CudaChannel(
        name="cu128",
        label="CUDA 12.8",
        sm_min=(7, 5),
        sm_max=(12, 0),
    ),
    "cu130": CudaChannel(
        name="cu130",
        label="CUDA 13.0",
        sm_min=(7, 5),
        sm_max=(12, 0),
    ),
}

# CUDA channels that may contain the legacy sm_50/60/70 kernels.
_LEGACY_CUDA_CHANNELS = ("cu126",)


# ---------------------------------------------------------------------------
# Torch version → modern CUDA channel mapping
# ---------------------------------------------------------------------------
# For legacy GPUs (Maxwell/Pascal/Volta) the channel is always cu126.
# For modern GPUs (Turing+) the channel depends on the torch version:
#   torch 2.8.0 / 2.10.0 / 2.11.0 → cu128
#   torch 2.13.0                  → cu130
# The modern channel tracks the CUDA version of the default PyPI wheel: 2.13.0
# is built against CUDA 13.0 (``cuda-toolkit==13.0.3`` in its metadata), and
# CUDA 13 has no kernels below Turing. Legacy parts stay on cu126, the last
# channel that carries sm_50/60/70 kernels.
# Other releases require an explicit wheel compatibility audit.
# This table is the single central mapping; update it when a new torch
# version changes its modern CUDA channel.


def _torch_modern_cuda(version: str) -> str:
    """Return the modern CUDA channel for a given torch version."""
    mapping = {
        "2.8.0": "cu128",
        "2.10.0": "cu128",
        "2.11.0": "cu128",
        "2.13.0": "cu130",
    }
    if version not in mapping:
        raise ValueError(
            f"Unknown torch version {version!r}: CUDA wheel compatibility "
            "requires a resolver update"
        )
    return mapping[version]


def select_cuda_channel(arch: ArchProfile, torch_version: str) -> str:
    """Derive the CUDA channel name for a torch backend on an architecture.

    Legacy GPUs (Maxwell/Pascal/Volta) always use ``cu126``.  Modern GPUs
    (Turing+) use the torch version's modern CUDA channel.
    """
    modern = _torch_modern_cuda(torch_version)
    if arch.name in ("maxwell", "pascal", "volta"):
        return "cu126"
    return modern


# ---------------------------------------------------------------------------
# Backend specs
# ---------------------------------------------------------------------------

Status = Literal["verified", "needs_smoke_test", "experimental"]


@dataclass(frozen=True)
class BackendArchProfile:
    """One backend × architecture combination.

    ``cuda_channel`` is optional: for torch backends it is derived from the
    architecture + framework version via :func:`select_cuda_channel`, unless
    an explicit override is supplied here.  GRACE (TensorFlow) leaves it as
    ``None``/``""``.

    Attributes:
        framework_version: Torch or TF version string (e.g. ``"2.8.0"``).
        cuda_channel: Optional explicit CUDA channel override.
        upstream_supported: The upstream project declares this combination
            as supported.
        extra_packages: Additional pip packages for this combination.
        notes: Human-readable rationale.
    """

    framework_version: str
    cuda_channel: str | None = None
    upstream_supported: bool = True
    extra_packages: tuple[str, ...] = ()
    notes: str = ""
    # False only when the pinned framework wheel is known not to contain a
    # usable GPU runtime for this architecture (not merely untested upstream).
    gpu_runtime_available: bool = True

    @property
    def status(self) -> Status:
        """Architecture compatibility is not a workload certification."""
        if not self.upstream_supported:
            return "experimental"
        return "needs_smoke_test"

    @property
    def mliport_verified(self) -> bool:
        """Compatibility shim: never make a model-independent verified claim."""
        return False

    @property
    def workload_support(self) -> dict:
        """Exact model/runtime evidence is resolved separately by capabilities."""
        return {
            workload: {"status": "not_run", "evidence_id": None}
            for workload in (
                "installation",
                "single_point",
                "short_md",
                "energy_force_consistency",
                "neb",
                "neighbor_cache",
            )
        }


@dataclass(frozen=True)
class BackendSpec:
    """One MLIP engine backend.

    ``distribution`` and ``version`` pin installed metadata. ``source_url``
    optionally selects an immutable upstream commit when a released wheel
    cannot load the requested checkpoints. ``install_extra`` holds additional
    runtime packages; build requirements and environment stay explicit.

    Attributes:
        engine: Machine-readable key (``"uma"``, ``"mace"`` …).
        label: Human-readable name.
        distribution: pip package name.
        version: Upstream version string.
        framework: ``"torch"`` or ``"tensorflow"``.
        upstream_constraint: The framework version constraint declared by the
            upstream project (PEP 440 specifier).
        arch_profiles: Per-architecture-profile entries.
        venv_name: Filesystem name for the isolated venv.
        install_extra: Extra pip packages installed alongside this backend
            (e.g. ``("e3nn==0.4.4",)`` for MACE).  The backend's own package
            (``distribution==version``) is appended automatically.
        source_url: Optional Git URL ending in a full commit SHA.
        build_packages: Dependencies installed before a non-isolated source build.
        build_env: Explicit source-build policy, without replacing torch/TF pins.
    """

    engine: str
    label: str
    distribution: str
    version: str
    framework: str
    upstream_constraint: str
    requires_python: SpecifierSet
    arch_profiles: dict[str, BackendArchProfile] = field(default_factory=dict)
    venv_name: str = ""
    install_extra: tuple[str, ...] = ()
    source_url: str | None = None
    build_packages: tuple[str, ...] = ()
    build_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.venv_name:
            object.__setattr__(self, "venv_name", f".venv-{self.engine}")
        if not self.distribution or not self.version:
            raise ValueError(
                f"BackendSpec '{self.engine}' needs a non-empty distribution "
                f"and version"
            )
        if self.source_url and not re.search(
            r"@[0-9a-f]{40}(?:#subdirectory=[^\s]+)?$", self.source_url
        ):
            raise ValueError("Backend source must pin a full immutable Git commit")

    @property
    def requirement(self) -> str:
        """The pinned backend package requirement (``dist==version``)."""
        if self.source_url:
            return f"{self.distribution} @ {self.source_url}"
        return f"{self.distribution}=={self.version}"

    def install_packages(self) -> tuple[str, ...]:
        """Full list of packages to install for this backend.

        Includes the backend's own pinned package plus any ``install_extra``.
        """
        return (self.requirement, *self.install_extra)


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

BACKENDS: dict[str, BackendSpec] = {
    # ── UMA (FAIRChem) ────────────────────────────────────────────────
    "uma": BackendSpec(
        engine="uma",
        label="UMA (FAIRChem)",
        distribution="fairchem-core",
        version="2.27.0",
        framework="torch",
        upstream_constraint="torch~=2.13.0",
        requires_python=SpecifierSet(">=3.11,<3.15"),
        venv_name=".venv",
        install_extra=("warp-lang==1.17.0",),
        arch_profiles={
            "maxwell": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=False,
                notes="Experimental. fairchem-core 2.27.0 → torch~=2.13.0. "
                "Maxwell via cu126 legacy channel; upstream does not test this GPU.",
            ),
            "pascal": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="torch 2.13.0+cu126 includes sm_60 kernel. "
                "fairchem-core 2.27.0 constraint torch~=2.13.0 satisfied.",
            ),
            "volta": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Architecture profile: V100 (sm_70). "
                "torch 2.13.0+cu126 is the last CUDA-12.6 build with sm70 kernels; "
                "torch 2.15 drops cu126 wheels entirely.",
            ),
            "turing": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Modern CUDA (cu130) for Turing+; CUDA 13 has no kernels "
                "below Turing.",
            ),
            "ampere": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Modern CUDA (cu130) for Ampere.",
            ),
            "ada": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Architecture profile: RTX 4090. Modern CUDA (cu130) for Ada.",
            ),
            "hopper": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Modern CUDA (cu130) for Hopper.",
            ),
            "blackwell": BackendArchProfile(
                framework_version="2.13.0",
                upstream_supported=True,
                notes="Modern CUDA (cu130) for Blackwell.",
            ),
        },
    ),
    # ── MACE ──────────────────────────────────────────────────────────
    "mace": BackendSpec(
        engine="mace",
        label="MACE",
        distribution="mace-torch",
        version="0.3.17",
        framework="torch",
        upstream_constraint="torch>=1.12",
        requires_python=SpecifierSet(">=3.11"),
        install_extra=("e3nn==0.4.4",),
        arch_profiles={
            "maxwell": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=False,
                notes="Experimental. MACE 0.3.17 has torch>=1.12, no upper bound. "
                "Maxwell via cu126; upstream does not test this GPU.",
            ),
            "pascal": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="torch 2.8.0+cu126 includes sm60. "
                "MACE 0.3.17 keeps the torch 2.8 compile fixes.",
            ),
            "volta": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Architecture profile: V100 (sm_70). "
                "torch 2.8.0+cu126 includes sm70 kernel.",
            ),
            "turing": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "ampere": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "ada": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Architecture profile: RTX 4090 with modern CUDA (cu128).",
            ),
            "hopper": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "blackwell": BackendArchProfile(
                framework_version="2.8.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
        },
    ),
    # ── DPA / DeepMD ──────────────────────────────────────────────────
    "dpa": BackendSpec(
        engine="dpa",
        label="DPA (DeepMD-kit)",
        distribution="deepmd-kit",
        version="3.2.1",
        framework="torch",
        upstream_constraint="torch==2.11.0",
        requires_python=SpecifierSet(">=3.10"),
        # DPA4's SO(3) operations and the upstream neighbor-list path need
        # the PyTorch extra's e3nn / vesin dependencies. Keep optional fused
        # nvalchemi kernels out of the portable eager runtime. MPICH metadata
        # is needed when importing the wheel's compiled PyTorch operators.
        install_extra=(
            "e3nn==0.6.0",
            "vesin[torch]==0.6.2",
            "vesin-torch==0.6.2",
            "mpich>=5.0,<6",
        ),
        arch_profiles={
            "maxwell": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=False,
                notes="Experimental. The DPA4 runtime uses torch==2.11.0. "
                "Maxwell via cu126; must be smoke-tested on real hardware.",
            ),
            "pascal": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="P40 installation exposed a CUDA-wheel selection bug; "
                "torch 2.11.0+cu126 includes sm60 for sm61 compatibility and "
                "must be pinned including the +cu126 local version. Runtime "
                "model smoke retest is still required.",
            ),
            "volta": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Architecture profile: V100 (sm_70). "
                "torch 2.11.0+cu126 includes sm70 kernel.",
            ),
            "turing": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "ampere": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "ada": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Architecture profile: RTX 4090 with modern CUDA (cu128).",
            ),
            "hopper": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
            "blackwell": BackendArchProfile(
                framework_version="2.11.0",
                upstream_supported=True,
                notes="Modern CUDA (cu128).",
            ),
        },
    ),
    # ── NEP ───────────────────────────────────────────────────────────
    # NEP is a potential family, not a framework-specific network.  The ASE
    # runtime needs the compiled ``calorine`` extension (numpy + ASE); the
    # native runtime needs the separately built ``gpumd`` binary.  There is no
    # torch/tensorflow wheel to pin, so ``framework`` is ``"numpy"`` and the
    # arch profiles describe the CUDA toolkit the gpumd binary must target.
    "nep": BackendSpec(
        engine="nep",
        label="NEP (Calorine / GPUMD)",
        distribution="calorine",
        version="4.1",
        framework="numpy",
        upstream_constraint="calorine>=3.5; gpumd built from source",
        # PyPI's newest release is still 4.1; this commit adds GPUMD-master
        # format_version 1 support while keeping legacy nep4 parsing.
        source_url=(
            "git+https://gitlab.com/materials-modeling/calorine.git@"
            "aac49837b1fc82a9c26f6b39bcc048bafb23efe5"
        ),
        requires_python=SpecifierSet(">=3.9"),
        arch_profiles={
            "maxwell": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=False,
                notes="gpumd must be built for sm_50; CUDA 13 dropped Maxwell. "
                "Not verified by mliport.",
            ),
            "pascal": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="Build gpumd with CUDA_ARCH=-arch=sm_60.",
            ),
            "volta": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="V100 (sm_70). Build gpumd with CUDA_ARCH=-arch=sm_70; "
                "verified locally with GPUMD 5.9.1 + CUDA 12.9.",
            ),
            "turing": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="Build gpumd with CUDA_ARCH=-arch=sm_75.",
            ),
            "ampere": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="Build gpumd with CUDA_ARCH=-arch=sm_80.",
            ),
            "ada": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="Build gpumd with CUDA_ARCH=-arch=sm_89.",
            ),
            "hopper": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=True,
                notes="Build gpumd with CUDA_ARCH=-arch=sm_90.",
            ),
            "blackwell": BackendArchProfile(
                framework_version="12.9",
                upstream_supported=False,
                notes="gpumd must be built for sm_100/sm_120 with a CUDA "
                "toolkit that supports Blackwell. Not verified by mliport.",
            ),
        },
    ),
    # ── GRACE ─────────────────────────────────────────────────────────
    "grace": BackendSpec(
        engine="grace",
        label="GRACE",
        distribution="tensorpotential",
        version="0.6.0",
        framework="tensorflow",
        upstream_constraint="tensorflow<=2.20",
        requires_python=SpecifierSet(">=3.9"),
        install_extra=("grace-runtime==0.1.4", "numpy<2.6"),
        arch_profiles={
            # All GPU archs use TF 2.20.0 because tensorpotential 0.6.0
            # pins tensorflow<=2.20.  The only difference is Maxwell:
            # TF 2.20 official wheel build target starts at sm_60.
            "maxwell": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=False,
                extra_packages=("nvidia-cudnn-cu12==9.3.0.75",),
                notes="TF 2.20 official wheel build target starts at sm_60 "
                "(Pascal); Maxwell sm_50 is not in the wheel. A source-built "
                "TensorFlow is needed for Maxwell GPU execution.",
                gpu_runtime_available=False,
            ),
            "pascal": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=True,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="TF 2.20.0 + CUDA 12.5 + cuDNN 9.3. "
                "Official wheel includes sm_60 target.",
            ),
            "volta": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=True,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="Architecture profile: V100 (sm_70). "
                "TF 2.20.0 + CUDA 12.5 + cuDNN 9.3.",
            ),
            "turing": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=True,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="TF 2.20.0 + CUDA 12.5 + cuDNN 9.3. "
                "sm75 via sm70 SASS forward-compat.",
            ),
            "ampere": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=True,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="TF 2.20.0 + CUDA 12.5 + cuDNN 9.3. "
                "sm86 via sm80 SASS forward-compat.",
            ),
            "ada": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=True,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="Architecture profile: RTX 4090. TF 2.20.0 + CUDA 12.5 + "
                "cuDNN 9.3; sm89 explicitly compiled.",
            ),
            "hopper": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=False,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="TF 2.20.0 + CUDA 12.5 + cuDNN 9.3. "
                "compute_90 via PTX JIT (experimental).",
            ),
            "blackwell": BackendArchProfile(
                framework_version="2.20.0",
                upstream_supported=False,
                extra_packages=(
                    "nvidia-cudnn-cu12==9.3.0.75",
                    "grace-runtime-cuda12[cublas]==0.1.4",
                ),
                notes="TF 2.20.0 + CUDA 12.5 + cuDNN 9.3. "
                "Blackwell not in TF 2.20 build target; PTX JIT may work.",
            ),
        },
    ),
}


# SevenNet shares the .venv environment with UMA. The layout is deliberate
# (§3.1): its torch pin, CUDA channels and Python range must agree with UMA,
# which validate_shared_environments enforces at import.
BACKENDS["sevennet"] = BackendSpec(
    engine="sevennet",
    label="SevenNet",
    distribution="sevenn",
    version="0.13.0",
    framework="torch",
    upstream_constraint="torch>=2.0",
    requires_python=SpecifierSet(">=3.8"),
    venv_name=".venv",
    install_extra=("e3nn==0.6.0",),
    arch_profiles={
        arch: BackendArchProfile(
            framework_version=profile.framework_version,
            upstream_supported=profile.upstream_supported,
            notes=f"Shared .venv with UMA. {profile.notes}",
        )
        for arch, profile in BACKENDS["uma"].arch_profiles.items()
    },
)

# HyFF shares .venv-mace with MACE (same torch 2.8.0 pins and CUDA channels).
BACKENDS["hyff"] = BackendSpec(
    engine="hyff",
    label="HyFF",
    distribution="hyff",
    version="1.5.0",
    framework="torch",
    upstream_constraint="torch>=2.7",
    requires_python=SpecifierSet(">=3.11"),
    venv_name=".venv-mace",
    source_url=(
        "git+https://github.com/Tencent-Hunyuan/Hyra-results.git@"
        "30df54464935dd02e90e17560634560b58b04285#subdirectory=AI4Science/hyff"
    ),
    install_extra=(
        "warp-lang==1.10.1",
        "nvalchemi-toolkit-ops==0.3.1",
    ),
    arch_profiles={
        arch: BackendArchProfile(
            framework_version=profile.framework_version,
            upstream_supported=profile.upstream_supported,
            notes=f"Shared .venv-mace with MACE. {profile.notes}",
        )
        for arch, profile in BACKENDS["mace"].arch_profiles.items()
    },
)

#: Backends that are alternative *environments* for an existing model type
#: rather than a model type of their own. They are installable targets
#: (``--engines dpa-legacy``) but never appear in ``--model-type``.
LEGACY_BACKENDS: dict[str, BackendSpec] = {
    # ── DPA-2 checkpoints that only the pre-release DPA-2 runtime loads ──
    # DPA-SSE (SSE-VASP-dpa2.pt) is a DPA-2 checkpoint whose repformer layout
    # changed in deepmd-kit 3.0.0b4: the released runtime builds
    # ``linear1.matrix`` as 640x128 and ``proj_g1g2.matrix`` as 32x128, the
    # checkpoint stores 800x128 and 128x32. 3.0.0b3 is the newest release that
    # reconstructs the checkpoint with 226/226 tensors matched by name and
    # shape, so this environment pins it exactly (#61 DPA-SSE spec §5).
    "dpa-legacy": BackendSpec(
        engine="dpa-legacy",
        label="DPA (DeepMD-kit, DPA-2 pre-release runtime)",
        distribution="deepmd-kit",
        version="3.0.0b3",
        framework="torch",
        upstream_constraint="torch==2.3.1",
        requires_python=SpecifierSet(">=3.10,<3.13"),
        venv_name=".venv-dpa-legacy",
        arch_profiles={
            arch: BackendArchProfile(
                framework_version="2.3.1",
                # torch 2.3.1 has cu121 (sm_50..sm_90) and cu118 only; there is
                # no cu126/cu128 wheel for it, so every architecture uses cu121.
                cuda_channel="cu121",
                # torch 2.3.1+cu121 carries kernels up to sm_90: Blackwell
                # (sm_100/sm_120) has no build for this runtime at all.
                upstream_supported=arch not in {"maxwell", "blackwell"},
                notes=(
                    "torch 2.3.1+cu121; this is the exact build the deepmd-kit "
                    "3.0.0b3 wheel was compiled against."
                ),
            )
            for arch in (
                "maxwell",
                "pascal",
                "volta",
                "turing",
                "ampere",
                "ada",
                "hopper",
                "blackwell",
            )
        },
    ),
}

#: Every installable engine, model-type backends first.
ALL_BACKENDS: dict[str, BackendSpec] = {**BACKENDS, **LEGACY_BACKENDS}


def lookup_backend(engine: str) -> BackendSpec | None:
    """Return the installable backend spec for ``engine`` (model or legacy)."""
    return ALL_BACKENDS.get(str(engine).strip().lower())


def get_backend_arch_profile(engine: str, arch_name: str) -> BackendArchProfile | None:
    """Look up the backend×arch profile entry."""
    backend = lookup_backend(engine)
    if backend is None:
        return None
    return backend.arch_profiles.get(arch_name)


def effective_cuda_channel(
    backend: BackendSpec, arch: ArchProfile, bp: BackendArchProfile
) -> str:
    """Return the effective CUDA channel for a backend on an architecture.

    Torch backends derive the channel from the architecture + framework
    version unless an explicit override is set.  TensorFlow backends (GRACE)
    have no torch CUDA channel and return ``""``.
    """
    if backend.framework != "torch":
        return ""
    if bp.cuda_channel:
        return bp.cuda_channel
    return select_cuda_channel(arch, bp.framework_version)


def framework_versions(backend: BackendSpec) -> tuple[str, ...]:
    """Framework versions this backend is pinned to across architectures."""
    return tuple(
        sorted(
            {profile.framework_version for profile in backend.arch_profiles.values()}
        )
    )


def backends_for_venv(
    venv_name: str, backends: Mapping[str, BackendSpec] | None = None
) -> tuple[BackendSpec, ...]:
    """Every backend that owns ``venv_name`` (shared environments included)."""
    registry = ALL_BACKENDS if backends is None else backends
    return tuple(spec for spec in registry.values() if spec.venv_name == venv_name)


def environment_mates(
    backend: BackendSpec, backends: Mapping[str, BackendSpec] | None = None
) -> tuple[BackendSpec, ...]:
    """Every backend sharing ``backend``'s virtual environment."""
    return backends_for_venv(backend.venv_name, backends)


def validate_shared_environments(
    backends: Mapping[str, BackendSpec] | None = None,
) -> None:
    """Fail at import when engines sharing an environment disagree.

    Engines that share a ``venv_name`` must agree on framework, framework
    version and CUDA channel for every architecture profile.  A split is a
    data change (one ``venv_name`` field); silently forcing incompatible
    versions together is never allowed.
    """
    registry = ALL_BACKENDS if backends is None else backends
    groups: dict[str, list[tuple[str, BackendSpec]]] = {}
    for engine, spec in registry.items():
        groups.setdefault(spec.venv_name, []).append((engine, spec))
    for venv_name, members in groups.items():
        if len(members) < 2:
            continue
        base_engine, base = members[0]
        for engine, spec in members[1:]:
            if spec.framework != base.framework:
                raise ValueError(
                    f"shared environment {venv_name}: {engine} uses framework "
                    f"{spec.framework!r} but {base_engine} uses "
                    f"{base.framework!r}"
                )
        arch_names = set().union(*(set(spec.arch_profiles) for _, spec in members))
        for arch_name in sorted(arch_names):
            expected_version: str | None = None
            expected_channel: str | None = None
            for engine, spec in members:
                profile = spec.arch_profiles.get(arch_name)
                if profile is None:
                    raise ValueError(
                        f"shared environment {venv_name}: {engine} has no "
                        f"{arch_name} profile"
                    )
                if expected_version is None:
                    expected_version = profile.framework_version
                elif profile.framework_version != expected_version:
                    raise ValueError(
                        f"shared environment {venv_name}: {engine} pins "
                        f"{spec.framework} {profile.framework_version} on "
                        f"{arch_name}, but {base_engine} pins {expected_version}"
                    )
                if spec.framework == "torch":
                    arch_profile = ARCH_PROFILES[arch_name]
                    channel = effective_cuda_channel(spec, arch_profile, profile)
                else:
                    channel = profile.cuda_channel or ""
                if expected_channel is None:
                    expected_channel = channel
                elif channel != expected_channel:
                    raise ValueError(
                        f"shared environment {venv_name}: {engine} selects CUDA "
                        f"channel {channel!r} on {arch_name}, but {base_engine} "
                        f"selects {expected_channel!r}"
                    )


def python_versions_for(engine: str) -> tuple[str, ...]:
    """Supported Python versions for one backend's environment.

    Intersects mliport's own range, every backend sharing the environment's
    ``requires-python``, and every framework wheel's Python range.  The result
    is the authoritative list the installer enforces and the docs render.
    """
    backend = lookup_backend(engine)
    if backend is None:
        raise KeyError(engine)
    constraint = PROJECT_REQUIRES_PYTHON
    for owner in backends_for_venv(backend.venv_name):
        constraint &= owner.requires_python
        for version in framework_versions(owner):
            key = (owner.framework, version)
            if key in FRAMEWORK_PYTHON:
                constraint &= FRAMEWORK_PYTHON[key]
    return tuple(v for v in SUPPORTED_PYTHON_VERSIONS if v in constraint)


def runtime_stack_text(engine: str, lang: str = "en") -> str:
    """Human-readable runtime stack of one backend for the generated docs.

    For torch/TensorFlow backends the version is the pinned framework wheel.
    NEP has no framework wheel: Calorine sits on NumPy/ASE (resolved by the
    installer, not pinned here), and the only version in its arch profiles is
    the **CUDA Toolkit** the separately built ``gpumd`` binary targets.  Those
    two must never be rendered as one "numpy 12.9".
    """
    backend = lookup_backend(engine)
    if backend is None:
        raise KeyError(engine)
    versions = "/".join(framework_versions(backend))
    if backend.framework == "numpy":
        if lang == "zh":
            return (
                f"`{backend.requirement}`（NumPy/ASE 由安装器解析；"
                f"gpumd 需用 CUDA Toolkit {versions} 编译）"
            )
        return (
            f"`{backend.requirement}` (NumPy/ASE, resolved by the installer; "
            f"gpumd built with CUDA Toolkit {versions})"
        )
    return f"`{backend.requirement}` ({backend.framework} {versions})"


def architecture_verification(
    engine: str, cc_major: int, cc_minor: int
) -> tuple[str | None, bool]:
    """Return ``(classification, real_hardware_tested)`` for one engine/GPU.

    Both the installer planner and ``doctor`` read this one field so they can
    never disagree about whether a backend/GPU pair has real-hardware
    evidence.  The packaged audit JSON is authoritative; when it has no entry
    the registry state is used instead of guessing.
    """
    engine = "dpa" if engine == "dpa-legacy" else engine
    classification: str | None = None
    real_hardware = False
    try:
        import json
        from pathlib import Path

        # Prefer the file next to this module: editable checkouts run from the
        # repository root, where ``importlib.resources.files("mliport")`` may
        # resolve to the outer namespace directory.
        data_path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "compatibility"
            / "gpu_architecture_theory.json"
        )
        raw = data_path.read_text(encoding="utf-8")
        audit = json.loads(raw)
        for entry in audit.get("entries", []):
            if entry.get("backend") == engine and [cc_major, cc_minor] in entry.get(
                "compute_capabilities", []
            ):
                classification = str(entry.get("support_classification"))
                real_hardware = bool(entry.get("real_hardware_tested"))
                break
    except (OSError, ValueError, KeyError, TypeError):
        classification = None
    if classification is None:
        arch = classify_gpu(cc_major, cc_minor)
        if arch is not None and engine in {
            "mace",
            "dpa",
            "grace",
            "uma",
            "sevennet",
            "hyff",
            "nep",
        }:
            profile = get_backend_arch_profile(engine, arch.name)
            classification = (
                "experimental"
                if profile and not profile.upstream_supported
                else "resolver_only"
            )
    return classification, real_hardware


def backend_environment_rows(lang: str = "en") -> list[dict[str, str]]:
    """One row per backend for the generated documentation matrix."""
    rows: list[dict[str, str]] = []
    for engine, backend in BACKENDS.items():
        versions = python_versions_for(engine)
        rows.append(
            {
                "engine": engine,
                "label": backend.label,
                "environment": backend.venv_name,
                "python": ", ".join(versions),
                "runtime": runtime_stack_text(engine, lang),
            }
        )
    return rows


__all__ = [
    "ALL_BACKENDS",
    "BACKENDS",
    "FRAMEWORK_PYTHON",
    "LEGACY_BACKENDS",
    "PROJECT_REQUIRES_PYTHON",
    "SUPPORTED_PYTHON_VERSIONS",
    "architecture_verification",
    "backend_environment_rows",
    "backends_for_venv",
    "environment_mates",
    "framework_versions",
    "lookup_backend",
    "python_versions_for",
    "runtime_stack_text",
    "validate_shared_environments",
]


# Fail at import if two engines sharing a venv disagree on framework pins.
validate_shared_environments()
