"""Statistical prepare-and-measure BB84 batch simulator."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatchOutcome:
    sent_bits: int
    detected_bits: int
    sifted_bits: int
    errors: int

    @property
    def detection_rate(self) -> float:
        return self.detected_bits / self.sent_bits

    @property
    def qber(self) -> float:
        if self.sifted_bits == 0:
            return float("nan")
        return self.errors / self.sifted_bits


def simulate_bb84_batch(
    bits_per_batch: int,
    transmission: float,
    noise_qber: float,
    rng: np.random.Generator,
    eve_intercepts: bool = False,
) -> BatchOutcome:
    """Sample aggregate BB84 counts from their exact binomial distributions.

    For independent pulses, detections are binomial, half of detections survive
    basis sifting on average, and sifted-bit errors are binomial. Intercept and
    resend contributes a 25% sifted-bit error probability before channel flips.
    This samples the count statistics without allocating arrays for every bit.
    """
    if bits_per_batch <= 0:
        raise ValueError("bits_per_batch must be positive")
    if not 0.0 <= transmission <= 1.0:
        raise ValueError("transmission must be between 0 and 1")
    if not 0.0 <= noise_qber <= 1.0:
        raise ValueError("noise_qber must be between 0 and 1")

    detected_bits = int(rng.binomial(bits_per_batch, transmission))
    sifted_bits = int(rng.binomial(detected_bits, 0.5))
    eve_error_probability = 0.25 if eve_intercepts else 0.0
    combined_error_probability = (
        eve_error_probability
        + noise_qber
        - 2.0 * eve_error_probability * noise_qber
    )
    errors = int(rng.binomial(sifted_bits, combined_error_probability))

    return BatchOutcome(
        sent_bits=bits_per_batch,
        detected_bits=detected_bits,
        sifted_bits=sifted_bits,
        errors=errors,
    )
