"""Local stdio MCP server for Audio Restorer + AI.

Install the optional SDK with ``python -m pip install -r requirements-mcp.txt``.
"""

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover - depends on optional installation
    raise SystemExit(
        "This server requires the MCP Python SDK 1.x. Install the compatible version with: "
        "python -m pip install -r requirements-mcp.txt"
    ) from exc

from core.mcp_tools import AudioMCPTools


server = FastMCP(
    "Audio Restorer + AI",
    instructions=(
        "Process files locally under ENCHANCER_AUDIO_ROOT only; never overwrite a source. "
        "For a user asking to clean and improve a track, use enhance_audio: it profiles the "
        "noise floor from quiet passages, applies analysis-guided EQ, and then performs safe "
        "LUFS/true-peak mastering. Denoising is skipped (and reported in warnings) when the "
        "recording has no quiet region, because an unguided filter measurably damages dense "
        "material. Use inspect_audio or analyze_track for diagnostics; auto_master alone only "
        "changes overall gain. Tonal diagnoses use band levels relative to 500 Hz-2 kHz, not "
        "percentage-of-energy splits. This project has no dedicated neural model for all "
        "generative artifacts, so report the returned limitations and do not claim every "
        "artifact was removed. Do not use pitch/time alteration or noise-adding "
        "post-processing as audio cleanup."
    ),
)
_tools: AudioMCPTools | None = None


def _get_tools() -> AudioMCPTools:
    global _tools
    if _tools is None:
        _tools = AudioMCPTools()
    return _tools


@server.tool()
def inspect_audio(audio_path: str) -> dict[str, Any]:
    """Inspect audio metadata for a file inside ENCHANCER_AUDIO_ROOT."""
    return _get_tools().inspect_audio(audio_path)


@server.tool()
def analyze_track(audio_path: str) -> dict[str, Any]:
    """Measure loudness, peaks, spectral bands, and current track recommendations."""
    return _get_tools().analyze_track(audio_path)


@server.tool()
def enhance_audio(
    audio_path: str,
    output_path: str | None = None,
    target_lufs: float = -14.0,
    true_peak_ceiling_dbtp: float = -1.0,
    noise_reduction: bool = True,
    noise_reduction_amount: float = 0.2,
    tone_correction: bool = True,
    de_ess: bool = False,
) -> dict[str, Any]:
    """Clean gently, apply analysis-guided EQ, then master to a safe WAV.

    This is a conservative DSP workflow, not a dedicated generative-artifact
    repair model. It does not change pitch or timing or add noise. Review the
    before/after measurements and listen to the output.
    """
    return _get_tools().enhance_audio(
        audio_path=audio_path,
        output_path=output_path,
        target_lufs=target_lufs,
        true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
        noise_reduction=noise_reduction,
        noise_reduction_amount=noise_reduction_amount,
        tone_correction=tone_correction,
        de_ess=de_ess,
    )


@server.tool()
def auto_master(
    audio_path: str,
    output_path: str | None = None,
    target_lufs: float = -14.0,
    true_peak_ceiling_dbtp: float = -1.0,
) -> dict[str, Any]:
    """Create a safe gain-only PCM-24 WAV master and return its report and path.

    The tool never overwrites an existing destination. If output_path is omitted,
    it creates a unique *_mastered.wav file next to the input inside the allowed root.
    """
    return _get_tools().auto_master(
        audio_path=audio_path,
        output_path=output_path,
        target_lufs=target_lufs,
        true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
    )


def main() -> None:
    # MCP stdio transport reserves stdout for protocol frames.
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
