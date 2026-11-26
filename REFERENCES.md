# References

1. R. D. Engle et al., “Implementing the decoy state protocol in a practically
   oriented Quantum Key Distribution system-level model,” *Journal of Defense
   Modeling and Simulation*, 2019. [Article
   (DOI: 10.1177/1548512917698053)](https://doi.org/10.1177/1548512917698053).
   Table 5 reports the USTC-Xinglin system parameters and the signal-state gain
   and QBER used here as the Channel 1 baseline anchor: gain `6.36e-3` and QBER
   `1.44%`. The paper also reports 20 km channel length, 5.6 dB channel loss,
   3.5 dB receiver loss, and 10% detector efficiency. This project's simplified
   `transmission` field uses the reported signal gain as a per-sent-signal
   detection probability. It does not reproduce the full decoy-state system.

2. S. M. Ahmadian et al., “Replication data for fast quantum key distribution,”
   CORA Repositori de Dades de Recerca, 2022. [Dataset
   (DOI: 10.34810/data190)](https://doi.org/10.34810/data190). The repository
   describes experimental photon-count measurements for a polarization-based
   quantum channel with different configurations. It is listed as a future
   calibration/validation source; this project version does not load or
   transform the dataset.

## How to interpret the configured channels

Channel 1 uses the published signal gain and QBER as its anchor. The remaining
channels are synthetic variants around that anchor to create a multi-channel
selection task. Drift and abrupt-change amplitudes are also synthetic stress
tests. They are configuration choices, not additional published measurements.
