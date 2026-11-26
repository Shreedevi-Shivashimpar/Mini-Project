# Autonomous Dynamic Multi-Channel QKD via Deep Reinforcement Learning

An educational simulation asking whether independently trained Deep Q-Network
(DQN) agents can select among changing BB84 channels and improve a defined
throughput/error/switching tradeoff over Greedy and Round-Robin policies.

> **Scope:** This is an aggregate statistical simulation, not a real QKD
> implementation, optical-device model, deployment design, or security proof.
> The throughput value is a key-throughput proxy, not a secure key rate. Eve
> cases are controlled attack experiments; the reported results do not prove
> attack detection or security of any generated bits.

## Research question

Can DQN learn a useful channel-selection policy from measured estimates when
channel loss and error conditions change over time? Does its performance differ
from Greedy and Round-Robin under ordinary conditions and under attacks on all
channels or on one configured channel?

## Simulation

The simulator samples aggregate BB84 counts using their binomial distributions:

1. Each sent pulse is detected with the selected channel's transmission
   probability.
2. Half of detected pulses are expected to survive random basis sifting.
3. Sifted-bit errors are sampled from the configured channel QBER, with
   intercept-and-resend Eve adding a 25% error probability before independent
   channel flips are applied.

This is statistically equivalent for the aggregate counts under the stated
independent-pulse assumptions, but it does not model individual optical states,
detectors, finite-key security, authentication, reconciliation, or privacy
amplification.

### Channel parameter grounding

The first channel is anchored to a published BB84 system-level reference that
reports a signal-state gain of `6.36e-3` and signal-state QBER of `1.44%` for a
system with 20 km channel length, 5.6 dB channel loss, 3.5 dB receiver loss, and
10% detector efficiency. In this simulator, `transmission` means the probability
of a detection per sent signal pulse, so the reference gain is used as the
baseline detection probability. See [REFERENCES.md](REFERENCES.md).

The other three channel baselines are synthetic variations around that anchor.
Slow drift and abrupt changes are also synthetic stress-test settings; they are
not extracted from a measurement time series. They are explicitly labeled so
results are not presented as experimental findings. The public “Replication
data for fast quantum key distribution” dataset contains experimental photon
counts from several polarization-channel configurations and is a candidate for
future calibration or external validation; this version does not ingest its
files directly.

### Changing channels and Eve scenarios

Each channel has a base detection probability and QBER. A seeded sinusoidal
drift plus one abrupt change per episode produces changing conditions. The
probabilities are clipped to valid ranges. Seeds make generated profiles and
outcomes reproducible.

Evaluation includes:

* `none`: no Eve.
* `fixed`: intercept-and-resend Eve attacks every channel throughout the
  episode.
* `intermittent`: a periodic attack affects every channel during the configured
  part of each period.
* `targeted_fixed`: Eve attacks only the configured target channel(s) throughout
  the episode.
* `targeted_intermittent`: Eve intermittently attacks only the configured
  target channel(s).

The default targeted channel is index `2` (Channel 3). The agent does not observe
Eve's attack flag or the true channel parameters. QBER can rise due to ordinary
noise as well as Eve, so these experiments do not establish that an attack was
detected.

### Policies and training

* **DQN:** a NumPy network with one 64-unit ReLU hidden layer, replay buffer,
  target network, and epsilon-greedy exploration.
* **Greedy:** selects the channel with the largest estimated one-step reward,
  including the same error penalty and switching cost.
* **Round-Robin:** cycles through channels in index order.

The default configuration trains ten DQN agents with independent initialization
seeds and separate training environment seed blocks. Every agent is evaluated
on the same 50 held-out evaluation seeds for each scenario. The baselines use
those same evaluation seeds once each. Each episode begins with the same
calibration batch on every channel for all policies.

The DQN observes smoothed detection-rate and QBER estimates, normalized
cumulative sifted-bit evidence, the normalized age of each channel's latest
measurement, and the previous channel. An unmeasured channel starts with age
`1.0`; a just-measured channel starts at age `0.0`. The evidence feature is
normalized by `evidence_reference_sifted_bits` in `config.json`. Eve's attack
flag and the simulator's true hidden conditions remain unavailable to the
agent. Reward is:

`reward_scale * (sifted_bits / sent_bits - error_penalty * errors / sent_bits) - switch_cost`

The reward is a configurable learning objective, not a QKD security threshold.

## Metrics

* **Sifted bits per batch:** detected bits with matching Alice and Bob bases.
* **Key-throughput proxy per sent bit:** sifted bits divided by sent bits; not
  a secure key rate.
* **Estimated QBER:** pooled observed errors divided by pooled sifted bits.
* **Detection rate:** detected bits divided by sent bits.
* **Switch count/rate:** channel changes and the fraction of action transitions
  that change channels.
* **Mean reward:** the documented objective averaged over batches.

`summary.csv` aggregates held-out episodes; DQN rows span all independent
training agents and evaluation seeds. `summary_by_training_seed.csv` reports
each DQN agent separately, so variation between trained agents is visible.
`paired_comparison.csv` reports DQN-minus-baseline differences using the same
evaluation seeds for both policies. Its 95% bootstrap intervals resample DQN
training seeds and matched evaluation seeds as separate axes. Positive QBER or
switch-rate deltas favor the baseline; positive throughput or reward deltas
favor DQN. These intervals describe the configured simulation and are not a
security claim.
`channel_selection_summary.csv` reports post-calibration selection frequency
for every channel and policy. `targeted_channel_selection.csv` gives the
selection frequency for attacked channels in targeted scenarios; its
`variation_source` column says whether the reported spread is across DQN
training agents or baseline evaluation seeds. The graph's scenario labels are
wrapped for readability. Its error bars show one standard deviation, not a
confidence interval.

## Setup and run

Requires Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The default run saves to `outputs/`:

* `results_by_run.csv` - policy results for each scenario, evaluation seed, and
  DQN training seed.
* `summary.csv` - overall scenario/policy means and standard deviations.
* `summary_by_training_seed.csv` - each independently trained DQN's evaluation
  summary over the 50 held-out seeds.
* `paired_comparison.csv` - paired DQN-versus-baseline deltas with 95% crossed
  bootstrap intervals.
* `channel_selection_summary.csv` - post-calibration selection share by
  scenario, policy, training seed, and channel.
* `targeted_channel_selection.csv` - compact summary of how often each policy
  selects an attacked channel after calibration.
* `policy_comparison.png` - plots for throughput proxy, QBER, switching, and
  reward.
* `dqn_model_seed_*.npz` - weights for each trained DQN agent.

Change channel and DQN settings in `config.json`. Use
`targeted_channel_indices` to choose which zero-based channel indices Eve
attacks. Keep training and evaluation seed ranges separate.

Run the focused checks with:

```powershell
python -m unittest discover -s tests -v
```

## Presentation takeaway

Present this as a controlled simulation study. Report the full tradeoff across
throughput, QBER, and switching, and state clearly if DQN does not outperform a
baseline. The measured system values ground one channel anchor; the other
channels and all temporal changes remain synthetic. No result from this
simulation establishes secure key generation.

## Local Git and GitHub

The project includes a `.gitignore` for environments, caches, and generated
results. To initialize a local repository, use `git init`, then add and commit
the files. To connect it to GitHub later, create an empty repository under your
account, add its URL as `origin`, and push your chosen branch. No remote is
configured by this project.
