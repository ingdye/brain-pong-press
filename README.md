# brain_pong

A Pong game paradigm for fMRI neurofeedback experiments.

## 📖 Overview

`brain_pong_press` is an updated version of `brain_pong` (https://github.com/CNIR-SIN/brain-pong-press.git) with additional 'mouse press' component. The purpose of this additional component is (1) to train participants with delayed response and (2) to allow continous response.

Response will be made with mouse buttons. When the 'left' button is pressed, the bar will go up. When the 'right' button is pressed, the bar will go down. Longer press will shift bar farther. When the button is released, bar stops moving. Other features are identical to previous version.


### ⚙️ Configuration

All paradigm parameters are configurable via YAML files (see `configs/sample_config.yaml`). All size and speed parameters use normalized units relative to the game window, ensuring consistent relative scaling across different window sizes.


## 💾 Installation

First, clone the current repository:

```bash
git clone https://github.com/CNIR-SIN/brain-pong-press.git
```

Set up the project's `conda` environment and install the package: 

```bash
cd brain-pong-press
conda env create -f environment.yml
conda activate brain-pong-press
pip install -e .
```

Test the install by printing out the help. The help text should print (see below):
```bash
brain_pong_press --help
```

### Examples

**Basic usage** - Run 3 blocks with 5 trials each using default parameters and constant difficulty. No paddle lag or different send/receive speeds are configured:

```bash
brain_pong_press <output_dir> --blocks 3 --trials 5
```

**Sample game** - Run with custom parameters and adaptive difficulty levels. No paddle lag is configured, and the receive speed is slightly slower than the send speed:

```bash
brain_pong_press <output_dir> --blocks 3 --trials 5 --config configs/sample_config.yaml --levels configs/sample_levels.yaml
```

**Pilot experiment** - Run pilot experiment. This runs 10 60s trials for 10 blocks with a 6s paddle control lag and a 6-7s receive speed:

```bash
brain_pong_press <output_dir> --blocks 10 --trials 10 --config configs/pilot_config.yaml --levels configs/pilot_levels.yaml
```

## 📁 Output

The game saves:
- **Trial-level data**: Frame-by-frame game state data for each trial (`blockXX_trialXX.tsv`)
- **Block summaries**: Trial performance/difficulty details for each block (`blockXX.tsv`)
- **Log files**: Detailed execution logs for each block (`blockXX.log`)