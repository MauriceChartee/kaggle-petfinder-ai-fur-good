# Shelter Match

[**Open the live demo**](https://mauricechartee.github.io/kaggle-petfinder-ai-fur-good/) · [Watch the 1 min 55 s walkthrough](https://youtu.be/DW9aCvwYvUA) · [Open the Kaggle notebook](https://www.kaggle.com/code/n0isyboy/shelter-match-which-gifts-should-a-sponsor-match)

![Shelter Match. One sponsor pool, six rescue funds. An orange cat and a black and white dog sit together.](docs/cover.png)

A sponsor can match twenty RM10 gifts. Should a shelter use the whole pool on the first twenty donations? Shelter Match protects a first match for each fund, uses evidence from a randomized pilot to allocate extra matches and opens the balance when time runs short.

This is a simulation for [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good). All shelter visits, offers, donations and settlements are fictional. No PetFinder.my records, personal data or payment credentials are collected. The demo has no network dependencies after loading.

## Try three decisions

1. **Give twice.** Choose Food pantry and simulate RM10. The first gift sends RM20 to the shelter. On the next visit the same fund gets RM10. Change to Vaccinations, or skip ahead to open matching. Export the simulated ledger from Activity.
2. **Change the evidence.** In Plan a pool, try another pilot or edit the counts. Try equal rates and notice how priority disappears. Set the pool to RM130 and apply the plan. A new cycle should have 13 slots. Reset demo restores the original example.
3. **Challenge the result.** In Sponsor lab, compare stable response, uneven traffic, a shift in response, no effect, low response and offers that deter giving. Change the budget, pilot size or fees. This section uses the notebook's 36 evaluation settings, independent of custom donation cycles.

## What the simulation supports

Each comparison averages 300 fresh pilot/month pairs. The table uses 1,000 visits per month, 2,000 pilot visits per arm per fund, an RM200 sponsor pool and fixed RM10 gifts. Differences are calculated before rounding. Intervals describe simulation uncertainty under the chosen assumptions.

| Condition | First come, RM | Shelter Match, RM | Difference, RM | Paired 95% interval, RM |
| --- | ---: | ---: | ---: | ---: |
| Stable response | 848.80 | 882.37 | +33.57 | +31.21 to +35.92 |
| Uneven traffic | 1,087.37 | 1,104.33 | +16.97 | +14.56 to +19.37 |
| Shifted effects | 849.13 | 847.00 | −2.13 | −4.50 to +0.23 |
| No matching effect | 797.53 | 797.47 | −0.07 | −0.16 to +0.03 |
| Low response | 391.17 | 391.17 | 0.00 | 0.00 to 0.00 |
| Offers deter giving | 815.17 | 792.87 | −22.30 | −24.76 to −19.84 |

Under stable response, all six funds received a match in 300 of 300 months versus 249 for first come. Pacing without initial protection raised RM6.83 more than Shelter Match but reached only 3.10 funds on average. With 200 observations per arm, only 14 of 300 pilots passed the screen and the gross gain fell to RM1.07. Real fundraising lift is unknown.

## From pilot to offer

- Each fund has a plain and matched Bernoulli arm. The Beta(1,19) posterior mean is `(gifts + 1) / (visits + 20)`. Only the assigned offer and its outcome reach the model. The simulator alone can evaluate both outcomes.
- The share of additional gifts per match is `(p_offer − p_plain) / p_offer`. A fund qualifies if the mean difference exceeds 2.4 posterior standard deviations, a conservative heuristic. Use the top two qualifying funds. When fewer than two qualify, any fund may use extra slots. At least 100 visits per arm are required.
- Before general release, keep one slot per unserved fund. With k slots left and p the mean fitted plain rate, open matching to all when remaining visits, counting the current one, fall to `ceil((k + 2√k + 2) / p)`. This heuristic can open immediately. Only completed eligible gifts spend sponsor funds. One match adds RM10 even if the demo gift is larger.
- The embedded example uses 24,000 fictional visits. The planner repeats the fit in JavaScript for new counts. Sponsor lab compares six policies over two pilot sizes, three budgets and six conditions. See the [full results](evidence/results.json) and [summary](evidence/summary.txt).

## Costs and safeguards

At 1,000 monthly users making one visit each, the static demo fits [GitHub Pages for public repositories](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site). Inference runs in the browser. At RM0 hosting and RM0 inference, the stable scenario's RM682.37 in donor money and RM200 sponsor contribution leave RM793.66 after modeled fees. This uses the [Stripe Malaysia domestic online card rate](https://stripe.com/en-my/payments/pricing) of 3% plus RM1 per donor transaction and assumes a single fee-free sponsor settlement. Actual receipts are zero. Fees, taxes, refunds, abuse controls, staff and a payments backend require verification before a field trial.

A real pilot would require a verified shelter, a prefunded sponsor pool, atomic reservations with expiry, signed payment events, unique settlement IDs, refunds and reconciliation. The local browser blocks repeat clicks within a visit. Refreshing clears the ledger. Do not use this static page to process payments.

## Reproduce

Use Python 3.10+ and a modern browser. No extra packages, API keys, GPU or dataset downloads are needed for the model, build, tests or offline demo.

```sh
mkdir -p outputs
python3 build.py > outputs/summary.txt
python3 -m unittest -v
python3 -m http.server 8000 --bind 127.0.0.1 --directory outputs
```

Open `http://127.0.0.1:8000/demo.html`, or just open the generated HTML file. The build also writes a standalone `analysis.ipynb` and `results.json`. The [Python source](matching.py) contains all rates, seeds and thresholds. The notebook runs end to end on CPU. The repository includes both the [executed notebook](evidence/analysis-executed.ipynb) and a [clean copy for reruns](evidence/analysis.ipynb). The model uses Python's standard library. The chart uses IPython when present and also prints the values.

[16 unit tests](evidence/tests.txt) include full notebook replay. [109 browser checks](evidence/browser-checks.json) cover plan validation, fresh fits, 1,000-visit replays, exhaustion, CSV export, 36 study settings and widths from 320 to 1,440 pixels. To regenerate browser evidence, install Chromium with Playwright or set `CHROMIUM_PATH` to an existing Chromium-based browser. Optional commands with uv follow.

```sh
uv run --no-project --with playwright python check_browser.py
uv run --no-project --with playwright --with imageio-ffmpeg python capture_demo.py
```

GitHub Pages serves `docs/index.html`, a byte-for-byte copy of the tested demo. The [walkthrough](docs/walkthrough.mp4) uses actual browser interactions with burned-in captions and a [WebVTT transcript](docs/walkthrough.vtt).

## Data and assets

The base rates and traffic mixes are hypothetical. The low-response sensitivity case uses two published rounded response rates, 1.8% and 2.1%, from [Karlan and List, 2007, Table 2A](https://doi.org/10.1257/aer.97.5.1774). Their sample comprised previous donors contacted by US direct mail. This provides a scale check only. No individual records are included. The [illustration and its generation prompt](assets/README.md) are included for reproducibility.

## License

The software, including the notebook code, is available under the [MIT License](LICENSE).
The original written documentation, including the notebook narrative, is licensed under
[Creative Commons Attribution 4.0 International](LICENSE-DOCS.md).
The notebook published on Kaggle is also available under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
