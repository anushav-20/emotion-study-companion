# Contributing

## Workflow

1. Create a branch from `main`: `feat/class-dashboard`, `fix/...`, `docs/...`.
2. Make your change and run the app locally (`python app.py` in `backend/` and `npm run dev` in `frontend/`).
3. Send a sample frame and chat message to the API and check the responses.
4. Open a pull request using the checklist below.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/): `feat: ...`, `fix: ...`, `docs: ...`.

## Where does my code go?

| You're adding… | Put it in |
| --- | --- |
| Model or training changes | `backend/model/` |
| Image or text signal logic | `backend/utils/` |
| Endpoints | `backend/app.py` |
| UI | `frontend/src/` |

## Pull request checklist

- [ ] The app starts and the affected flow works end to end
- [ ] New logic is covered by a test where the project has a test setup, or the PR explains how it was checked
- [ ] No secrets, credentials or real personal data are committed
- [ ] README and `docs/ARCHITECTURE.md` updated if behaviour or structure changed
