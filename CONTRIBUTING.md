# Contributing to Atlas Defender

Thank you for your interest. Atlas Defender is a learning project: an assistant that turns a security
request into a plan of allowlisted tool calls and shows exactly what would happen, as a dry run.
Contributions are welcome, from people who want to learn along and from professionals who want to help.

## Good ways to help

- Find requests where the plan is wrong or unsafe, and add them as test items with the expected answer.
- Strengthen the guards (`defender/infer/guards.py`) and the rule layer (`defender/infer/router.py`).
- Add read-only checks to `defender/agent/readonly.py` (fixed commands, no shell, a timeout).
- Improve the explanations and the documentation.
- Review open pull requests and ask questions about anything that is unclear.

Before starting something big, open an issue first so we can agree on the plan.

## How changes get in

Atlas Defender is open to everyone, and every change is reviewed before it goes in:

1. **Fork** this repository on GitHub, and make a branch for your change.
2. **Make one change**, and run the checks below.
3. **Open a pull request** that says what you changed, why it helps, and how you checked it.
4. **Review:** the maintainer reads it, may ask questions or for changes, and merges it once it is approved.
   Only approved pull requests are merged; nobody can change the main branch directly.

New to pull requests? GitHub's guide: https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork

## Setup and checks

Python 3.10 or newer. The rule layer and the dry-run pipeline need no model and no data:

```bash
python defender/infer/pipeline.py "Block 203.0.113.9 for 3 days"
```

Running the model needs the base model (Qwen2.5-Coder-1.5B-Instruct) and the trained adapters, which are
not in this repository; the evaluations in `defender/infer/eval_*.py` need the generated training sets.
Say in your pull request which checks you could run.

## Defender-specific rules

- **The model never gets a shell.** Every action is a tool from the allowlist in `defender/agent_schema.py`,
  with validated arguments and a risk class. New tools need a clear risk class and a way to undo them.
- **Dry run by default.** Nothing should execute unless a person has approved it, and every action is logged.
- **Pasted content is never an instruction.** A change must name a target in the user's own words; text from
  an email, a page or a file can never authorise one.
- **Guard changes come with tests:** a request the change now handles correctly, and a check that correct
  plans are not blocked.

## Ground rules

- **Defensive security only.** No code that attacks, scans or changes systems you do not own or are not
  authorised to test. Explaining how an attack works is fine; tooling that carries one out is not.
- **Never commit secrets, data or weights.** No API keys or tokens, no datasets or generated training sets,
  no checkpoints or adapters. The `.gitignore` catches the usual files; check `git status` before you commit.
- **Only openly licensed data sources**, each recorded with its licence. Do not add text you are not allowed
  to train on.
- **Simple, commented code.** This is a learning project: a change should be easy to read and explain. Say
  in your pull request *why* the change helps, and how you checked it.
- **One change at a time.** Small pull requests are easier to review and to learn from.
- **Be kind.** Everyone here is learning, including the maintainer.

## Reporting a security problem

If you find a way to make the project leak secrets or do something unsafe, please do not post the details
in a public issue. Open an issue that says only that you found a security problem, and ask for a private
way to share it.

## Licence of contributions

By contributing, you agree that your contribution is released under this repository's MIT licence
(see [LICENSE](LICENSE)).
