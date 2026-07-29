# Getting this on GitHub

Copy-paste, top to bottom. Replace `<your-username>` everywhere.

## 1. Create the empty repo on GitHub

Go to <https://github.com/new>:

- **Repository name:** `cardioguard`
- **Description:** `Robustness & explainability audit of ECG arrhythmia detection (MIT-BIH, AAMI, inter-patient DS1/DS2)`
- **Public**
- **Do NOT** tick "Add a README", "Add .gitignore", or "Choose a license" — this folder already has all three, and pre-adding them creates a merge conflict on the first push.

Click **Create repository**, then leave that page open.

## 2. Push from your machine

```bash
cd path/to/cardioguard

git init
git add .
git commit -m "CardioGuard: inter-patient ECG arrhythmia classifier with robustness and Grad-CAM audit"
git branch -M main
git remote add origin https://github.com/<your-username>/cardioguard.git
git push -u origin main
```

If you use SSH instead of HTTPS:

```bash
git remote add origin git@github.com:<your-username>/cardioguard.git
```

### If `git push` asks for a password

GitHub stopped accepting account passwords over HTTPS. Either:

- Use the [GitHub CLI](https://cli.github.com/): `gh auth login`, then push normally — it handles credentials for you. (`gh repo create cardioguard --public --source=. --push` replaces steps 1 and 2 entirely.)
- Or create a Personal Access Token at <https://github.com/settings/tokens> (classic, scope `repo`) and paste it when prompted for the password.

## 3. Polish the repo page

On the repo's main page, click the gear next to **About** on the right:

- **Description:** `1-D CNN for 5-class AAMI arrhythmia detection on MIT-BIH under the strict inter-patient DS1/DS2 protocol, with a corruption-robustness sweep and 1-D Grad-CAM audit.`
- **Topics:** `ecg` `arrhythmia-detection` `deep-learning` `pytorch` `mit-bih` `explainable-ai` `grad-cam` `robustness` `healthcare-ai` `signal-processing`

## 4. Before you call it done

The README's **Results** tables are placeholders (`_0.xxx_`). Run the pipeline and fill them in with your real numbers — an empty results table on a repo linked from a résumé is worse than no table:

```bash
bash scripts/run_all.sh          # numbers land in runs/baseline/*.json
```

Then commit the filled-in README **and** the Grad-CAM figures, which are worth showing on the repo page:

```bash
mkdir -p assets
cp runs/baseline/gradcam/gradcam_V.png assets/gradcam_V.png
git add README.md assets/
git commit -m "Add DS2 results, robustness sweep and Grad-CAM figure"
git push
```

Then add the figure to the README under **Grad-CAM**:

```markdown
![Grad-CAM on ventricular beats](assets/gradcam_V.png)
```

Note that `.gitignore` excludes `data/`, `runs/` and `*.pt`, so the ~100 MB of PhysioNet data and your checkpoints stay out of the repo. `assets/` is tracked, which is why the figures get copied there.

## 5. Updating later

```bash
git add -A
git commit -m "describe what changed"
git push
```

---

### Résumé link

Once pushed, the GitHub link on your résumé points at:

```
https://github.com/<your-username>/cardioguard
```
