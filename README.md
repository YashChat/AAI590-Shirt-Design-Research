# Cross-brand retrieval of men’s shirt designs

Yash Chaturvedi · Individual AAI 590 capstone · University of San Diego

**[Final report (PDF)](reports/AAI590_Final_Report.pdf)** · **[Executed notebook (PDF)](reports/AAI590_Master_Notebook.pdf)** · [Master notebook](AAI590_Master.ipynb) · [Open in Colab](https://colab.research.google.com/github/YashChat/AAI590-Shirt-Design-Research/blob/main/AAI590_Master.ipynb)

PITRO is the clothing brand that inspired this individual capstone. Given a reference shirt, can a designer find shirts from other brands with a similar knit, embroidery or pattern and inspect what buyers said about them? The project pairs cross-brand design retrieval with source-linked buyer feedback. A separate Indian marketplace pilot examines asking prices and ratings for an affordability brief.

## What the experiment found

The international catalogue contains 240 shirts from 16 brands. All 240 received text matches. The image pipeline used 263 distinct photographs of 216 shirts. Review analysis covered 37 comments on 18 shirts from five brands.

| Top-five retrieval metric | Eligible shirts (brands) | Colour and texture | Original encoder | Tuned encoder | Longer-trained encoder | Frozen SqueezeNet |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Recorded design-term agreement | 136 (16) | 19.92% | 23.94% | 25.37% | 21.08% | 29.01% |
| Alternate-photo hit rate | 26 (7) | 51.10% | 31.69% | 36.69% | 40.16% | 68.96% |

Frozen SqueezeNet ranked first on both tasks. Among the scratch encoders, longer training raised alternate-photo hit rate from 36.69% to 40.16%, while design-term agreement fell from 25.37% to 21.08%. For PITRO, the first metric in the table is the closer test of a design shortlist. It measures how often a labelled neighbour shares a retailer-recorded term with the query. The second asks whether another photograph of the same garment appears among the five nearest images.

All five systems were evaluated on the same eligible shirts per metric, with equal weight per brand. The earlier three-method design-term comparison had 140 eligible shirts. Adding the two systems reduced the shared set to 136 because retrieved designs can lack recorded terms. Alternate-photo retrieval required multiple views. These experiments used previously examined brands. Perceived similarity and sales demand remain untested.

## Reading the notebook

| Sections | What they show |
| --- | --- |
| 1–5 | Load and check source snapshots, clean listings, balance brands, explore the Indian pilot, construct the text index and prepare images. |
| 6–7 | Build the denoising autoencoder from scratch in NumPy, train it with held-out brands, select checkpoints and compare with a colour-and-texture baseline. |
| 8–10 | Link and deduplicate reviews, extract garment features and summarize feedback across represented brands. |
| 11–15 | Audit missing and excluded data, visualize prices and assortment, inspect a visual retrieval example and screen Indian listings for affordability. |
| 16–18 | Execute the earlier optimization plan, plot training and validation loss and compare tuned checkpoints against both reference methods. |
| 19–21 | Run the extended learning-rate search with early stopping, extract frozen SqueezeNet features and compare all five methods on common queries. |

The original encoder compressed 768 RGB values to 12 features. Each initial trial ran for 30 epochs with batches of four. The optimization experiment compared widths of 8, 12 and 24 at learning rates of 0.1 and 0.3 across four brand-held-out folds (24 fits). Validation reconstruction error selected each fold’s checkpoint and configuration. The extended experiment ran 32 trials across four folds, with widths of 12 and 24, learning rates of 0.03, 0.1, 0.3 and 0.9, a 150-epoch cap and patience of 12 epochs. All four folds selected 24 units at a learning rate of 0.9. Their best checkpoints occurred at epochs 145, 143, 147 and 149. One of the 32 trials stopped early.

For the experiments added in response to instructor feedback, see notebook Sections 19–21. The report describes the pretrained baseline in §4.4 and the extended training procedure in §4.6. Results §§5.1–5.2 cover optimization and the final comparison, with all five systems in Table 5.2.

## Reproducing the outputs

The PDFs and the notebook’s saved outputs are available directly on GitHub. To execute the analysis, obtain the two frozen archives below from the author or request access through their Drive links. The first code cell verifies both SHA-256 hashes. The [research sheet](https://docs.google.com/spreadsheets/d/1fIMnaoGJ1keeZD0aCFFBheG7g9ybYpOQgZVNm0qF7gg/edit) records source listings and buyer feedback.

| Frozen input | SHA-256 |
| --- | --- |
| [AAI590_catalogue_snapshot.zip](https://drive.google.com/open?id=15hu2kbgvKu-G5mnSZkeXgejGf1Ai-3dd) | `76d14db760265c7566bd593894c5e1e8aa4dcd4d639fd0a3ada7f4e5804437c8` |
| [AAI590_balanced_inputs.zip](https://drive.google.com/open?id=1t9cdS6ovE3Pv96bEk4QJier15rAsQvvv) | `6171b4b31025febf61e14048e09581ecc827ecb8f6604335e28c185c859b860d` |

1. Open the notebook in Colab or in a local Jupyter environment.
2. Place both ZIP files in the working directory. In Colab, the first cell can alternatively retrieve them from Drive after you sign in with an account that has file access.
3. Run all cells from the beginning. A CPU is sufficient. The local verification used Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. Section 20 also requires compatible PyTorch and Torchvision installations (the saved CPU run used 2.5.1 and 0.20.1, respectively) and access to the ImageNet-1K V1 SqueezeNet 1.1 weights on the first run.

## Repository files

| File | Purpose |
| --- | --- |
| [Final report](reports/AAI590_Final_Report.pdf) | Nine-page capstone article, including methods, results, limitations and references. |
| [Editable final report](reports/AAI590_Final_Report.docx) | Word version of the final capstone article. |
| [Master notebook PDF](reports/AAI590_Master_Notebook.pdf) | Printable export of the 21 executed sections, with code, figures and saved outputs. |
| [Master notebook](AAI590_Master.ipynb) | Executable source for the complete analysis. |
| [README](README.md) | Project overview, evidence, file guide and instructions for reproducing the analysis. |

### What the archives contain

**AAI590_catalogue_snapshot.zip**

| File | Contents |
| --- | --- |
| `products.json` | Catalogue product records, each with its listing URL |
| `views.json` | One entry per product photograph, pointing to its product |
| `image_pixels.npy` | One 16 × 16 RGB thumbnail per photograph (768 values) |
| `market.json` | 16 Indian marketplace listings: marketplace, asking price, MRP, star rating, review count |
| `reviews.json` | Reviews for the Indian pilot listings, with date and text source |
| `trends.json` | Weekly Google Trends interest for "polo shirt" and "knitted polo" in India |
| `external_reviews.json` | Additional review records; loaded but not used in the analysis |

### Earlier submissions

| File | Purpose |
| --- | --- |
| [Initial methodology](AAI590_Methodology.pdf) | Earlier project methods submission. |
| [Assignment 5.1](reports/AAI590_Assignment_5_1_Experimental_Methods_Draft.pdf) | Experimental methods draft documenting the initial model and proposed tuning experiment. |
| [Results and conclusion](reports/AAI590_Results_and_Conclusion.pdf) | Audited results draft from the completed tuning experiment. |

## AI assistance

**Tool:** OpenAI ChatGPT ([GPT-6.2 Astra]) was used. No other AI tools were used.

| Task | Where it appears | How it was checked |
| --- | --- | --- |
| Finding and collecting retailer listings | Research sheet; both frozen archives (notebook Section 1) | Each listing has a `Link verification` status, and only rows marked "Product page verified" enter the sample (Section 2). |
| Paraphrasing buyer reviews | Feedback rows used in Sections 8–10 | Every row has a `Text source` label that separates paraphrases from retailer wording. |
| Code development | Notebook Sections [LIST, e.g. 6–7, 16, 19–21] | All cells were run top to bottom; assertions check input hashes, sample size and fold separation. |
| Interpreting results | "Observation" cells; report Sections 5–6 | Every number in the report and this README is taken from the notebook's saved outputs. |
| Drafting and formatting | Final report, this README ||

