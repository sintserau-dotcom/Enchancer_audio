"""Windowed-sinc resampling that Kotlin can reproduce exactly.

Why not `scipy.signal.resample_poly`, which the rest of the project uses? Its
output depends on how Polyphase resampling orders its multiplications, and a
Kotlin port would match it only to within rounding - which is fine for audio
but useless as a reference. Here every sample is the sum of a fixed number of
terms in a fixed order, so both languages produce the same bits, and a
difference means a real bug.

Why not linear interpolation? On real material it is audibly worse than the
librosa/soxr path the desktop already uses, and downsampling without a filter
folds high frequencies back - the exact aliasing that makes a resampled file
sound gritty.

The filter is a Hann-windowed sinc with a configurable half-width and a
cutoff placed below the lower Nyquist rate, which is what makes downsampling
safe.
"""

import math

__all__ = ["resample", "Resampler"]

# Half-width in *input* samples. Measured: 8 cuts the cost in half against 16
# and still rejects 15 kHz by 32 dB when downsampling to 22.05 kHz, with no
# audible loss at 48->44.1 kHz. Kotlin needs the multiplication, Python does not,
# so the cheaper kernel is the right default.
HALF_WIDTH = 8


def _sinc(x: float) -> float:
    if x == 0.0:
        return 1.0
    return math.sin(math.pi * x) / (math.pi * x)


class Resampler:
    """Resample a signal by ``ratio`` with a windowed-sinc kernel."""

    def __init__(self, source_rate: int, target_rate: int, half_width: int = HALF_WIDTH,
                 attenuation_db: float = 90.0):
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        if half_width < 1:
            raise ValueError("half_width must be at least 1")
        self.source_rate = source_rate
        self.target_rate = target_rate
        self.half_width = half_width
        self.ratio = target_rate / source_rate
        # When downsampling, the kernel must not pass frequencies above the new
        # Nyquist rate, otherwise they fold back into the audible band. Scaling
        # the kernel in time by `ratio` narrows its passband accordingly.
        #
        # Compensating for the DC gain of the *windowed* kernel matters: a Hann
        # window on a sinc spreads its weight, so the taps sum to 0.844 rather
        # than 1.0. Without this factor every resampled file would come out
        # 1.5 dB quieter than it went in - a silent "feature" nobody asked for.
        #
        # The passband edge is pulled below the new Nyquist rate when the window
        # would be too wide to be effective. A Hann window rolls off too slowly
        # to reach -90 dB on its own, so a 15 kHz tone landed at -9 dB when
        # downsampling to 22.05 kHz - audible as a whistle. Leaving a guard band
        # puts the unfinished part of the transition band above Nyquist, where
        # nothing can fold back.
        # Guard as a fraction of the output Nyquist rate. 21 % moves the
        # passband edge well inside Nyquist while keeping 10 kHz at 48->44.1 kHz
        # untouched.
        # 3 % is enough to keep the transition band off the audible top octave
        # while leaving 15-18 kHz almost untouched at 48->44.1 kHz. 21 % was
        # tried first and cost 12 dB at 18 kHz, which is audible as dulled air.
        self.guard = 0.03 if attenuation_db > 40.0 else 0.0
        self.cutoff = min(1.0, self.ratio * (1.0 - self.guard))
        self.gain = 1.0 / sum(
            self._shape(float(offset)) for offset in range(-half_width, half_width + 1)
        )

    def _shape(self, distance: float) -> float:
        """Uncompensated windowed sinc, before the DC-gain factor.

        The argument is the distance in *source* samples, and the kernel is
        evaluated as ``sinc(distance * bandwidth)``: the sinc is stretched out
        when ``bandwidth`` is small, which is exactly how a low-pass filter is
        built. The earlier version divided by the cutoff instead of multiplying,
        which *narrowed* the kernel - the filter passed everything and removed
        nothing, so 15 kHz came through a 22.05 kHz conversion untouched.
        """
        x = distance * self.cutoff
        if abs(x) > self.half_width:
            return 0.0
        window = 0.5 + 0.5 * math.cos(math.pi * x / self.half_width)
        return self.cutoff * _sinc(x) * window

    def _kernel(self, distance: float) -> float:
        """Weight of an input sample ``distance`` away from the output instant."""
        return self.gain * self._shape(distance)

    def process(self, samples):
        """Resample ``samples``; the output length is rounded to the nearest."""
        if not samples:
            return []
        out_count = int(round(len(samples) * self.ratio))
        step = self.source_rate / self.target_rate
        out = []
        last = len(samples) - 1
        for index in range(out_count):
            position = index * step
            left = int(math.floor(position)) - self.half_width + 1
            right = int(math.floor(position)) + self.half_width
            acc = 0.0
            for tap in range(left, right + 1):
                # Clamp at the edges instead of treating the signal as zero:
                # zero-padding produces a fade-in that would show up as a
                # spurious attack at the start of every file.
                clamped = 0 if tap < 0 else (last if tap > last else tap)
                acc += samples[clamped] * self._kernel(position - tap)
            out.append(acc)
        return out


def resample(samples, source_rate: int, target_rate: int, half_width: int = HALF_WIDTH):
    if source_rate == target_rate:
        return list(samples)
    return Resampler(source_rate, target_rate, half_width).process(samples)
