# RTAI 2025 Course Project

This repository contains the template code for the RTAI 2025 course project.

## Environment Setup

We provide you with two options to set up the required Python environment, to ensure dependencies are the same as the ones we will use for evaluation.

If you prefer conda environments we provide a conda `environment.yaml` file which you can install (after installing [conda](https://docs.conda.io/projects/conda/en/latest/commands/install.html) or [mamba](https://mamba.readthedocs.io/en/latest/installation.html)) via

```bash
$ conda env create -f ./environment.yaml
$ conda activate rtai-project
```

For `mamba` simply replace `conda` with `mamba`.

Alternatively you can install a [Python virtual environment](https://docs.python.org/3/library/venv.html) with pip.
To evaluate your solution, we are going to use Python 3.10.
You can create a virtual environment and install the dependencies using the following commands:

```bash
$ virtualenv venv --python=python3.10
$ source venv/bin/activate
$ pip install -r requirements.txt
```

Note if you install with pip you want to follow this guide [here](https://support.gurobi.com/hc/en-us/articles/360044290292-How-do-I-install-Gurobi-for-Python) and especially this discussion [here](https://support.gurobi.com/hc/en-us/articles/360040113232-How-do-I-resolve-the-error-grbgetkey-command-not-found-or-grbgetkey-is-not-recognized) for the Gurobi installation.

## Running a Sample Specification

All testcases are located in `test_cases/<task_type>/`. From the project root run:

```bash
python -m project_code.main --spec test_cases/task1/task1_0.toml
```

The script prints `verified` or `not verified` (for Task 1 to Task 3); when the dev labels (`general_info.verified`) are present it additionally warns if your result differs from the reference. **NOTE**: The final testcases used for grading will not contain the `verified` field (thus we strip them before calling the individual tasks). (Note `task1_0`has been particularly added as a simple level 1 testcase to get you started.)

## Running All Specs

The grading harness is essentially the same as `project_code/evaluate.sh`. From the project root it automatically discovers every `.toml` file under `test_cases/` and executes it via `project_code/main.py`:

```bash
bash project_code/evaluate.sh
```

## Pytest

In order to get a quick overview of which test cases pass/fail in an easier format we provide a pytest-based test runner. For this `test_runner.py` parametrizes pytest over the same TOML files. Please note that we will NOT use this test runner for grading but rather a script akin to `project_code/evaluate.sh` relying on direct console output. However, it is a useful tool to quickly check your implementation against all provided test cases. Given that it is not grading relevant you are free to modify it as you see fit.

From the project root run:

```bash
python -m pytest
```

or, for a specific task type:

```bash
python -m pytest -k type2
```

or, for a single spec (note that on bash you don't need the quotes but on zsh you do):

```bash
python -m pytest 'test_runner.py::test_runner[type2:task2_4.toml]'
```

Pytest asserts that each task returns the expected boolean stored in `verified`. When no specs are present it still reports a placeholder test so CI stays green. Please note that for task 4 the test runner only checks whether your code runs without errors; it does not check whether the trained model meets the accuracy targets.

## Task Expectations

All task implementations should be placed in `project_code/main.py` in the corresponding functions: `task1`, `task2`, `task3`, and `task4`. There is no need to modify any other part of the template code. You are naturally free to create additional helper functions or files as needed. When we say "return verified" or "not verified" we mean returning the boolean true or false from the corresponding function which will then be printed as a string by the main script.

- **Task 1 (`type1`)** – You receive a single encoder (`network`) and a concrete input vector. Your task is to verify whether the tightest axis-aligned box around the encoded representation contains the target bounds ("verified") or not. An axis-aligned box is defined by its lower and upper bounds in each of the latent dimensions (encoder output).

- **Task 2 (`type2`)** – Given a latent box (`box_lower`, `box_upper`) and a classifier, verify whether the classifier maintains the prediction computed at the box center for every latent vector in the box.

- **Task 3 (`type3`)** – Given both an encoder and a classifier, determine whether the composed classifier(encoder(x)) is label-consistent for all perturbations described by `general_info.formula` with respect to the given input `x`. If so, return "verified", otherwise "not verified".

- **Task 4 (`type4`)** – Train the specified model architecture so that it satisfies the target clean/adversarial accuracies (`target_accuracy_clean`, `target_accuracy_adv`) when used with the given classifier. Store the resulting weights in `trained_model.pth` so that we can load and evaluate them when running the task. Importantly you should not commit the trained weights to the repository (we will run the training given your code and evaluate the resulting model). Note that we give you enough data to reach these accuracies within a reasonable time frame. The provided datasets are pre-normalized, so no additional normalization is necessary.

The models referenced in each task are created via `networks.get_network`, and the spec objects are generated by `code/utils/task_parsing.py`. **There should be no need to modify these files.**

## Further Notes on Task 4 Grading

Unlike Tasks 1 to 3 which are purely verification tasks, Task 4 requires you to train a model satisfying the given accuracy constraints. During evaluation, we will run your training code and then evaluate the resulting model on a held-out test set to check whether it meets the specified clean and adversarial accuracies. For this we will apply a reasonably strong adversarial attack (Multiple-restart PGD with ~200 steps) for each of the test samples. Scoring-wise, we give full points for an instance if both targets are met. Further, we give half points if both base values are met but at least one of the targets is missed. Otherwise no points are given. Unlike in Tasks 1-3 where the initial samples are not part of the final evaluation, for Task 4 we will include them in the final evaluation (but we will add a few additional cases that remain hidden). Thus make sure your training code does not overfit to the provided samples. Lastly, during the preliminary evaluation we will give you numbers on a fraction of the final test set so that you can get an idea of how well your training code performs there. However, the final evaluation will be done on the full test set.

## Time Limits

Each `.toml` specification has an associated time limit (in seconds) specified in `general_info.time`. Your implementation should respect these limits. During evaluation, if a task exceeds the time limit, it will be terminated and marked as "not verified" (task 1 to 3) or "failed" (task 4). Make sure to test your implementation against these time constraints. We note that the time limits are designed to be reasonable for efficient implementations (more than 4x longer than what we expect); excessive optimizations should not be necessary.

## Folder Structure

```
.
  README.md
  project_code/
    evaluate.sh        # Runs every spec via project_code/main.py
    main.py            # CLI entry point dispatching to task1-4
    networks.py        # Network factory used by the tasks
    utils/             # Spec parsing and helper utilities
  datasets/            # Datasets for Task 4 training
  networks/            # Predefined network weights
  samples/             # Explanations for Gurobi and Constraints
  test_cases/
    task1/, task2/, task3/, task4/  # TOML specs grouped by task
  test_runner.py       # Pytest parametrization over all specs
  requirements.txt     # Python dependencies
  environment.yaml     # Optional conda environment definition
```

## Getting Started

- (1) To get started, clone the repository and set up the environment as described above.
- (2) Follow the Gurobi license instructions below to obtain and set up your academic license.
- (3) Check out the sample specifications in the `test_cases/` directory to understand the input format and expected outputs.
- (4) Check the `samples/` directory for explanations on how to use Gurobi and an explanation of the constraints used in the tasks.
- (5) Start your implementation in `code/main.py` within the respective task functions.
- (6) Hint: Finding a suitable abstractions from the formulas to practical constraints on the input significantly helps across all tasks.

## Gurobi License

To use Gurobi, you need to obtain an academic license. You can get one for free by following the instructions on the [Gurobi Academic License page](https://www.gurobi.com/academia/academic-program-and-licenses).

0. Be in the ETH network (either on campus or via VPN). Follow [these instructions](https://unlimited.ethz.ch/en/help/network/vpn) to set up the VPN if you are not on campus.
1. Create an account with your academic email address by pressing on the "Claim Free License" button.
2. Select student and fill in the corresponding information - it is fine to guess the graduation date but select ETH Zurich as the institution.
3. You can create either a "WLS Academic" License or a "Named Academic" License - we will go with a **named licence** for easier use. For this on the left side select "Licenses" and then "Request" and then under "Named Academic License" press "Generate Now".
4. At this step you should be in the Academic Network to get your license key.
5. Copy the key of the form `grbgetkey <your-key>`. If you missed this you will still find the key under the "Licenses" tab.
6. (If not already done) Install the local environment by following the instructions below. This will contain the Python Gurobi package (named `gurobipy`).
7. In your terminal activate the project environment (rtai-project) and run the copied command `grbgetkey <your-key>`. This will download and set up your license locally. You should see a message similar to this:

```
info  : grbgetkey version 12.0.3, build v12.0.3rc0
info  : Platform is linux64 (linux) - "Pop!_OS 22.04 LTS"
info  : Contacting Gurobi license server...
info  : License file for license ID 2726806 was successfully retrieved
info  : License expires at the end of the day on 2026-10-23
info  : Saving license file...

In which directory would you like to store the Gurobi license file?
[hit Enter to store it in /home/<your_user>]:
```

8. Hit Enter to store it in the default location or change to your preferences. You should see the confirmation message.
9. You are done - Your system now has a Gurobi license set up.

After obtaining the license, set it up by following the instructions provided by Gurobi.

## Submission Notes

We will grade the repository by pulling the `master` branch on the announced dates. Ensure your final implementation is committed before the submission deadline.

## Other Information

- Project Introduction Slides: [here](https://files.sri.inf.ethz.ch/website/teaching/reliableai2025/materials/slides/ProjectIntroduction.pdf).
- General project-related questions can be asked on the [course forum](https://moodle-app2.let.ethz.ch/mod/moodleoverflow/view.php?id=1251021).
- For more specific questions regarding the tasks or implementation, please reach out via email to us directly at `robin.staab@inf.ethz.ch`.
