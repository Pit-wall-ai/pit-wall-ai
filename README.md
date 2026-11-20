# pit-wall-ai

## To contribute

1. Clone the repository
2. Create a new branch
3. Make changes
4. Commit changes
5. Push changes to the remote repository
6. Create a pull request

## Git Workflow — Step-by-Step Guide

This guide explains how to contribute to the **Pit Wall AI** project using Git and GitHub.

### Step 1 — Clone the repository (first time only)

Make sure you have accepted the GitHub repository invitation.

```bash
git clone <repository-url>
cd pit-wall-ai
```

Replace `<repository-url>` with the actual GitHub repository URL.

### Step 2 — Update your local main branch

Before starting a new task, always get the latest code:

```bash
git switch main
git pull origin main
```

### Step 3 — Create your feature branch

Create a separate branch for your task:

```bash
git switch -c feature/my-task
```

Examples of branch names:

- `feature/data-pipeline`
- `feature/ml-model`
- `feature/llm-agent`
- `feature/aws-infrastructure`
- `fix/data-validation`

### Step 4 — Make changes and commit

After modifying your files:

```bash
git status
git add .
git commit -m "feat: describe your changes"
```

Commit message examples:

- `feat: add OpenF1 data ingestion`
- `feat: implement pit stop prediction`
- `fix: handle missing lap times`
- `docs: update README`

Before using `git add .`, check `git status` to ensure you are not committing secrets, `.env` files, or large datasets.

### Step 5 — Push your branch to GitHub

```bash
git push -u origin feature/my-task
```

For subsequent pushes on the same branch:

```bash
git push
```

### Step 6 — Create a Pull Request (PR)

On GitHub:

1. Open the repository.
2. Click **Compare & pull request** (or **Pull requests → New pull request**).
3. Set the base branch to `main` and the compare branch to your feature branch.
4. Add a clear title and description.
5. Request a review from another team member.

**Do not merge your own PR without approval.**

### Step 7 — Review and merge

The reviewer should:

1. Check the code changes.
2. Verify that automated tests pass.
3. Leave comments if changes are needed.
4. Approve the PR when everything is ready.

Once approved, merge the PR into `main`.

### Step 8 — Start your next task

After your PR has been merged:

```bash
git switch main
git pull origin main
git switch -c feature/next-task
```

Always create new branches from the updated `main`.

---

### Useful Git Commands

| Command | Description |
|---|---|
| `git status` | Check modified files and current branch |
| `git branch` | List local branches |
| `git switch main` | Switch to the main branch |
| `git pull origin main` | Update local main |
| `git log --oneline -5` | Show the last 5 commits |
| `git diff` | View uncommitted changes |
| `git switch -c feature/name` | Create and switch to a branch |
| `git push` | Push committed changes |

### Important Rules

- Never push directly to `main`.
- Always create a feature branch.
- Always open a Pull Request.
- At least one other team member must review and approve before merging.
- Never commit credentials, `.env` files, or sensitive data.
- Do not use `git push --force` on shared branches.
- If you encounter a merge conflict, ask the team before attempting a risky fix.