# Submit a Hill Climb Lab controller

Once the organizers open submissions, upload `controller.zip` to the evaluator. It runs your controller on the competition courses and returns `submission.csv`. Upload that CSV to Kaggle to get your leaderboard score.

## 1. Get your participant credentials

- Open **IITRMS Autonomous PS2** using the Kaggle competition link shared by the organizers. Sign in, accept the rules, and join individually. [Kaggle competition help](https://www.kaggle.com/docs/competitions#joining-a-competition)
- The organizers will privately send your **participant ID** and **submission token**. Enter the token when the uploader prompts for it. Keep it out of your ZIP and Git commits.
- The evaluator is at `https://desktop-8oh20fa.tailf061a6.ts.net`. Its [API status page](https://desktop-8oh20fa.tailf061a6.ts.net/docs) can confirm it is reachable. The uploader in step 3 sends your ZIP there. Use the URL in the organizers' launch message if it differs.

## 2. Create `controller.zip`

Copy your runtime files into a staging folder, such as `controller_upload`. This example includes a model module and some weights. Include whichever files your own controller loads.

```text
controller_upload/
├── controller.py
├── model.py
├── weights/
│   └── controller.pt
└── README.md
```

- `controller.py` must define `control(observation, telemetry)` or `make_controller(seed)` returning a callable with those same two arguments. Each call returns `[throttle, brake, boost]` or `[throttle, brake]`. See the [starter controller](../examples/controller.py) and [controller inputs and actions](STUDENT_SANDBOX_MANUAL.md#controller-inputs-and-actions).
- Include your trained weights, preprocessing, and any modules or model assets loaded during evaluation. Resolve file paths from the controller folder, for example `Path(__file__).resolve().parent / "weights" / "controller.pt"`. If you use PyTorch, load the weights on the CPU and set the model to evaluation mode.
- The evaluator runs with Python 3.12, NumPy, the simulator, and CPU PyTorch, without network access. Keep the ZIP at or below **16 MiB compressed**, **128 MiB unpacked**, and **256 entries**, including folders. Leave datasets, logs, virtual environments, and credentials out of the runtime ZIP.

Open a terminal **inside** `controller_upload` and run the command for your system. Adjust the file list to match your staging folder. The commands create `controller.zip` one folder above it.

**Windows**

```powershell
py -3 -m zipfile -c ..\controller.zip controller.py model.py weights README.md
```

**macOS or Linux**

```bash
python3 -m zipfile -c ../controller.zip controller.py model.py weights README.md
```

For a single-file controller, omit `model.py weights README.md`. Open the resulting ZIP and check that `controller.py` is visible at the top level. If you use your file manager to make the ZIP, select the **contents** of the staging folder before compressing them. Keep your map generator and training reproduction notes for the [project handoff](../PS2.md#submission-format).

## 3. Send the ZIP to the evaluator

Put [`submit_controller.py`](../submission_server/submit_controller.py) next to `controller.zip`. Open a terminal in that folder and replace `YOUR_PARTICIPANT_ID` with the ID the organizers gave you. The uploader uses the `--team` option for that ID.

**Windows**

```powershell
py -3 submit_controller.py controller.zip --url https://desktop-8oh20fa.tailf061a6.ts.net --team YOUR_PARTICIPANT_ID
```

**macOS or Linux**

```bash
python3 submit_controller.py controller.zip --url https://desktop-8oh20fa.tailf061a6.ts.net --team YOUR_PARTICIPANT_ID
```

Paste your submission token at the prompt and press Enter. The terminal prints `Queued` and a submission ID. Keep it open until it prints `Saved submission.csv`. Allow time for the queue and all 46 courses. Use `--output my-run.csv` if you want to keep earlier receipts.

## 4. Submit the CSV on Kaggle

1. Open **IITRMS Autonomous PS2** through the competition link and click **Submit Predictions**.
2. Choose the `submission.csv` just returned by the evaluator and submit it unchanged. Keep both the `public` and `private` rows. [Kaggle file upload help](https://www.kaggle.com/docs/competitions#submitting-by-uploading)
3. Wait for processing and check **My Submissions** and the **Public Leaderboard**. Before the deadline, select the submission or submissions you want Kaggle to count in the final ranking, following the competition rules.

## Public and private scores

The evaluator runs the same submitted controller on **46 held-out courses**, split into two groups of **23**. Some official courses exceed the practice map grade limits. Unfinished courses earn progress points using the furthest distance reached. Kaggle verifies the receipt and reads the mean score for the relevant group. Higher is better. [Scoring formula](../PS2.md#evaluation)

| Score       | What it measures                                                                    | When you see it                                                                |
| ----------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| **Public**  | Your mean score on the public scoring group. Its tracks are held out from training. | During the event, on the live leaderboard.                                     |
| **Private** | Your mean score on a separate held-out group.                                       | After the deadline, on the leaderboard that determines final Kaggle standings. |

One ZIP produces one CSV containing both scores. The two scores can differ because the courses differ. [Kaggle leaderboard help](https://www.kaggle.com/docs/competitions#the-leaderboard)

## If a submission fails

| What you see            | What to check                                                                                                                                                                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Evaluator returns `401` | Check the evaluator URL, participant ID, and token issued to you.                                                                                                                                                                     |
| Evaluator returns `413` | Reduce your ZIP to 16 MiB or less.                                                                                                                                                                                                    |
| Evaluator returns `422` | Open the ZIP and check its root. Practice-run the same controller with the bundled weights and look for missing imports, incorrect paths, or invalid actions. [Headless practice run](STUDENT_SANDBOX_MANUAL.md#run-without-a-window) |
| Evaluator returns `429` | Let the queued run finish before retrying.                                                                                                                                                                                            |
| Kaggle rejects the CSV  | Use the original receipt from the official event with both rows intact. Re-run any pilot submission using your official token. If the error persists, share the evaluator submission ID and Kaggle error with the organizers.         |
