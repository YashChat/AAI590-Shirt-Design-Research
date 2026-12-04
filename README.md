# Cross-brand shirt design retrieval

Yash Chaturvedi · University of San Diego · AAI 590 Applied AI Capstone

Given a reference shirt, which designs from other brands share its visual or construction features? For shirts with buyer feedback, which features do reviewers discuss? This project combines an image encoder built from scratch, a text similarity index and traceable review analysis to answer those questions.

## Assignment 5.1 · Experimental Methods Draft

- [Read the methods report (PDF)](reports/AAI590_Assignment_5_1_Experimental_Methods_Draft.pdf) for the architecture diagram, fold sizes, loss function and optimization procedure.
- [Inspect the executed notebook](AAI590_Master.ipynb). Section 6 implements the forward pass, backpropagation and parameter updates in NumPy. Section 7 contains the training and evaluation outputs.
- [Open the research sheet](https://docs.google.com/spreadsheets/d/1fIMnaoGJ1keeZD0aCFFBheG7g9ybYpOQgZVNm0qF7gg/edit) for the underlying product and feedback records.

## Data and methods

| Evidence | Coverage | Use |
| --- | --- | --- |
| International catalogue | 240 shirts across 16 brands | Rank five other-brand designs using character-level TF–IDF and cosine similarity. |
| Product photographs | 263 distinct views of 216 shirts | Learn a 12-dimensional image representation and compare retrieval with a colour-and-texture baseline. |
| Buyer feedback | 37 distinct comments on 18 shirts across five brands | Link mentions of fit, fabric, appearance, construction and value to individual shirts. |
| Indian marketplace pilot | 16 listings, 13 with price and rating | Compare asking prices and screen listings for an affordability brief. Weekly search interest is analysed separately. |

## Training and evaluation

The denoising autoencoder maps 768 RGB values through layers of 48, 12 and 48 units to a 768-value reconstruction. Training adds Gaussian noise to the input and minimizes mean squared error against clean pixels. Each fold uses ten training brands, two validation brands and four test brands. All views of a shirt stay together.

The notebook ran 30 epochs per fold with a batch size of four and a learning rate of 0.3. It restored the checkpoint with the lowest validation reconstruction error. The saved run covers 120 epoch-level validation measurements. Evaluation measures top-five attribute agreement and retrieval of another photograph of the same shirt. The Module 6 search covers bottleneck widths of 8, 12 and 24 and learning rates of 0.1 and 0.3.

## Reproduce the notebook

1. Open [the master notebook in Colab](https://colab.research.google.com/github/YashChat/AAI590-Shirt-Design-Research/blob/main/AAI590_Master.ipynb) using an account with repository access, or download the notebook from GitHub and upload it to Colab.
2. Place `AAI590_catalogue_snapshot.zip` and `AAI590_balanced_inputs.zip` in the runtime working directory. Alternatively, the first cell can retrieve both from Google Drive when the signed-in account has access. The notebook checks both archives against their recorded SHA-256 hashes.
3. Choose **Runtime → Run all**. Sections 1–5 prepare the catalogue and inputs, 6–7 build and train the image model, and 8–15 cover reviews, data quality, exploratory analysis, a visual retrieval example and the pilot opportunity screen. Saved outputs can also be inspected directly on GitHub.

## Interpretation and attribution

The image and text rankings supply design comparables. Retailer attribute overlap is a proxy for similarity, and the review analysis describes the 18 shirts with feedback. The pilot score uses asking prices and ratings. Sales, margins and manufacturing feasibility would require separate evidence.

The denoising objective follows [Vincent et al. (2008)](https://doi.org/10.1145/1390156.1390294). ChatGPT assisted with collection, review paraphrasing, code development, interpretation and drafting. The notebook and report document those uses.

## Results and conclusion

[Read the results and conclusion draft](reports/AAI590_Results_and_Conclusion.pdf). Executed sections 16–18 of the master notebook compare six training configurations, plot training and validation losses, and evaluate the tuned encoders on the same shirts as both baselines.
