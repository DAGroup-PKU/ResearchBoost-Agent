"""Apply minimal Python 3.10 / MUSA base-image compatibility guards to installed site-packages.

These guards cover three narrow version mismatches between pinned RL/diffusion wheels
(`peft==0.22.0`, `vllm==0.33.0`) and the MUSA S5000 base image (Python 3.10, MUSA Triton,
`xgrammar==0.1.32`), without touching `torch`, `torch_musa`, or any compiled C++ bindings.
"""
from __future__ import annotations

from pathlib import Path
import sysconfig


def main() -> None:
    pure = Path(sysconfig.get_paths()["purelib"])

    # 1. peft 0.22.0 uses Python 3.11+ PEP 646 tuple unpacking (`*tuple[...]`) in an unused tuner.
    p = pure / "peft/tuners/waveft/waverec2d.py"
    src = p.read_text()
    old1 = "WaveletCoeff2d: TypeAlias = tuple[torch.Tensor, *tuple[WaveletDetailTuple2d, ...]]"
    old2 = "WaveletCoeffNd: TypeAlias = tuple[torch.Tensor, *tuple[WaveletDetailDict, ...]]"
    if old1 in src or old2 in src:
        src = src.replace(old1, "WaveletCoeff2d: TypeAlias = tuple[Any, ...]").replace(
            old2, "WaveletCoeffNd: TypeAlias = tuple[Any, ...]"
        )
        p.write_text(src)

    # 2. vllm 0.33.0 imports experimental Triton symbols absent in the base image's MUSA Triton.
    p = pure / "vllm/triton_utils/__init__.py"
    src = p.read_text()
    old_triton = (
        "    from triton.experimental import gluon\n"
        "    from triton.experimental.gluon import language as gl\n"
        "    from triton.language.core import _aggregate as aggregate  # noqa: E501"
    )
    new_triton = (
        "    try:\n"
        "        from triton.experimental import gluon\n"
        "        from triton.experimental.gluon import language as gl\n"
        "    except ImportError:\n"
        "        gluon = TritonLanguagePlaceholder()\n"
        "        gl = TritonLanguagePlaceholder()\n"
        "    try:\n"
        "        from triton.language.core import _aggregate as aggregate  # noqa: E501\n"
        "    except ImportError:\n"
        "        aggregate = TritonLanguagePlaceholder()"
    )
    if old_triton in src:
        p.write_text(src.replace(old_triton, new_triton, 1))

    # 3. vllm 0.33.0 LLM tool-parser modules import xgrammar>=0.2.8 symbols absent in the base
    #    image's xgrammar==0.1.32 (unused by MiniMax-H3 diffusion rollout).
    p = pure / "vllm/tool_parsers/structural_tag_registry.py"
    src = p.read_text()
    marker_s = "from xgrammar import StructuralTag, normalize_tool_choice"
    marker_e = "from vllm.entrypoints.openai.chat_completion.protocol"
    if marker_s in src and "class _XGStub:" not in src:
        guard_s = (
            "try:\n"
            "    from xgrammar import StructuralTag, normalize_tool_choice\n"
            "    from xgrammar import get_model_structural_tag as get_xgrammar_model_structural_tag\n"
            "    from xgrammar.openai_tool_call_schema import BuiltinToolParam, FunctionToolParam\n"
            "    from xgrammar.structural_tag import (\n"
            "        AnyTextFormat, ConstStringFormat, JSONSchemaFormat, OptionalFormat, OrFormat,\n"
            "        PlusFormat, RegexFormat, SequenceFormat, StarFormat, TagFormat,\n"
            "        TagsWithSeparatorFormat, TokenTriggeredTagsFormat, TriggeredTagsFormat,\n"
            "    )\n"
            "except ImportError:\n"
            "    class _XGStub:\n"
            "        def __init__(self, *args, **kwargs):\n"
            "            pass\n"
            "    StructuralTag = normalize_tool_choice = get_xgrammar_model_structural_tag = _XGStub\n"
            "    BuiltinToolParam = FunctionToolParam = _XGStub\n"
            "    (AnyTextFormat, ConstStringFormat, JSONSchemaFormat, OptionalFormat, OrFormat,\n"
            "     PlusFormat, RegexFormat, SequenceFormat, StarFormat, TagFormat,\n"
            "     TagsWithSeparatorFormat, TokenTriggeredTagsFormat, TriggeredTagsFormat) = (_XGStub,) * 13\n\n"
        )
        p.write_text(src[: src.index(marker_s)] + guard_s + src[src.index(marker_e) :])

    p = pure / "vllm/parser/harmony.py"
    src = p.read_text()
    marker_h = "from xgrammar import StructuralTag"
    if marker_h in src and "class _XGStub:" not in src:
        guard_h = (
            "try:\n"
            "    from xgrammar import StructuralTag\n"
            "    from xgrammar.openai_tool_call_schema import BuiltinToolParam, FunctionToolParam\n"
            "    from xgrammar.structural_tag import (\n"
            "        AnyTextFormat, ConstStringFormat, JSONSchemaFormat, OptionalFormat, OrFormat,\n"
            "        SequenceFormat, TagFormat, TagsWithSeparatorFormat, TriggeredTagsFormat,\n"
            "    )\n"
            "except ImportError:\n"
            "    class _XGStub:\n"
            "        def __init__(self, *args, **kwargs):\n"
            "            pass\n"
            "    StructuralTag = BuiltinToolParam = FunctionToolParam = _XGStub\n"
            "    (AnyTextFormat, ConstStringFormat, JSONSchemaFormat, OptionalFormat, OrFormat,\n"
            "     SequenceFormat, TagFormat, TagsWithSeparatorFormat, TriggeredTagsFormat) = (_XGStub,) * 9\n\n"
        )
        p.write_text(src[: src.index(marker_h)] + guard_h + src[src.index("from vllm.") :])

    print("SITE_COMPAT_PATCHES_OK")


if __name__ == "__main__":
    main()
