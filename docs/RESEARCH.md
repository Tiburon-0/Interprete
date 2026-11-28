# Problem and Motivation

Language is the glue that connects societies. As large language models proliferate globally, text sequence problems become increasingly salient. After all, Luis von Ahn—a computer scientist credited with cofounding Duolingo—spoke on the manner in which linguistic understanding paves the way for the sharing and grasping of knowledge across domains (TED, 2023). After completing this program, I plan to live and study abroad in Italy. Thus, the goal of this project was to apply a Transformer encoder-decoder built from scratch to explore the nuances of Italian while translating conversational Italian into its English counterpart.
From a business perspective, one of the most important engineering principles is simplicity. Conventionally, the optimal solution is found to be simple yet effective, as it minimizes maintenance costs and increases scalability. This particular deep learning approach respects that principle given the problem at hand. Transformer architecture, through attention, functions in a way that is both computationally efficient and similar to how we, as humans, learn and understand sentence structure. Vaswani et al. (2017) delve deeper into the ways in which the architecture outperforms others, some of which predate its innovation, such as Recurrent Neural Networks (RNNs) and Convolutional Neural Networks (CNNs).

## Data Exploration and Cleaning

During review of the dataset, I assessed that a significant proportion of the sentences—also referred to as token sequences—were essentially duplicates, aside from slight changes in context with respect to the dropped subject pronouns. Many of the Italian sentences were provided with multiple English translations, distinguishing 374,937 unique Italian sentences from the entire corpus, which spans 403,478 sentence pairs. Additionally, as the histogram below indicates, 99.9% of the sequences comprised 20 tokens or fewer, with the median Italian sentence length totalling 5 tokens.

![data analysis](../assets/data_analysis.png)

Paying consideration to the integrity of the data, the reference’s implementation of a row-by-row split using `train_test_split` proved unsuitable for this dataset. Implementing `train_test_split` instead of the substituted `GroupShuffleSplit` would have posed the risk of data leakage due to the fact that the model would have trained on a considerable portion of the token sequences allocated for the test data. Specifically, a row-by-row split would have leaked 5,904 test pairs (9.76%) whose Italian sentence also appeared in training, whereas the grouped split leaked none.
This scenario becomes immediately evident when reading the sentence: “Suo fratello è sposato, ma non ha figli.” In this sequence, the pronoun “suo” agrees with "fratello," the possessed noun, enabling the pronoun to take on an ambiguous meaning in the translation: “[Her or His] brother is married, but he does not have children.” When comparing the functionality of GroupShuffleSplit against train_test_split, the two differ in that the former groups rows as batch units. To dive deeper and elaborate on the GroupShuffleSplit function within the context of this study, rows comprising the same Italian sentences were grouped, with each group being segmented into either the train, validation, or test set—70, 15, and 15 percent, respectively. The following input/output table depicts the end-to-end process applied to the data.

### Data Input / Output Table

| Variable                       | Type              | Shape and Range                       | Encoding                                                                        |
| ------------------------------ | ----------------- | ------------------------------------- | ------------------------------------------------------------------------------- |
| Italian Sequence               | Interger Sequence | 20 tokens; IDs 0-14,999               | Lowercase, punctuation stripped, one ID per word; 0 = padding, 1 = unknown word |
| English so far (decoder input) | Integer sequence  | 20 tokens; IDs 0-13,759               | Same cleanup; starts with [start]; shifted one word right of target             |
| Next-word prediction (output)  | Probabilities     | 20 positions x 15,000 words; each 0-1 | Softmax over the English vocab at every position                                |
| Translation (final)            | Text              | Up to 19 words                        | Greedy decoding: pick the most likely word until the [end]                      |

## Setup/Neural Network Implementation

While designing this project, I adapted the transformer architecture—particularly the encoder, decoder, positional embedding, and training pipeline—from that which had been laid out within the COMP 4531 Week 9 Jupyter Notebook, English-Spanish Translation: Transformer (Dalton, 2026). The underlying concepts are expanded in Deep Learning with Python, 3rd edition and its accompanying Jupyter Notebooks (Chollet & Watson, 2025; Dalton, 2026). Further, Chollet & Watson (2025) continue to expand upon the transformer architecture presented below, which was originally developed by research scientists at Google and proposed in their literature titled Attention Is All You Need (Vaswani et al., 2017).
Figure 1. Transformer architecture. Reproduced from Vaswani et al. (2017).

![transformer architecture](../assets/transformer_architecture_attention_is_all_you_need.png)

The aforementioned reference material was chosen with respect to its underlying similarities to my project’s design goals. In particular, Chollet & Watson (2025) demonstrated the capability of the Transformer architecture using an English-to-Spanish translation model. Their implementation places English as the source language, with Spanish being the target. By contrast, Vaswani et al. (2017) provide a more robust architecture, shown in the comparison table below, though this model proved capable with a more compact structure.

### Transformer Base vs. Italian-English Model

|                          | Transformer Base (Vaswani et al., 2017) | ITA - ENG Architecture |
| ------------------------ | --------------------------------------- | ---------------------- |
| Encoder + Decoder Blocks | 6+6                                     | 1+1                    |
| Model Width              | 512                                     | 256                    |
| Attention Heads          | 8                                       | 4                      |
| Feed-forward width       | 2,048                                   | 256                    |
| Position information     | Sine/cosine                             | Learned                |
| Vocabulary               | 37k shared subwords                     | 15k words per language |
| Parameters               | 65M                                     | 15M                    |

My study implements Italian as the source language, with English being the target. Notably, the Spanish and Italian linguistic etymologies share a number of commonalities with respect to both of them being Romance languages with Latin roots. At a structural level, some of these commonalities include verb conjugation, gendered nouns, and dropped subject pronouns.
Rather than taking on the painstakingly slow approach of manually writing their nuances and rules using various if-else blocks, each of the aforementioned grammatical rules can be more efficiently learned as patterns through deep learning algorithms—though these algorithms are notoriously expensive computationally. Sentence meaning is dependent upon the entire sequence of tokens and the context, rather than individual tokens. Reliance upon the latter inevitably introduces ambiguity, as demonstrated by the aforementioned Italian sentence: “Suo fratello è sposato, ma non ha figli.”

## Architecture Breakdown

The transformer architecture uses self-attention and multi-head attention to project each sequence into a subspace, map, and evaluate the tokenized sequences for their meaning. Vaswani et al. (2017) define self-attention—particularly scaled dot-product attention—to be the function (shown below) that relates various positions of a given token sequence in vector space as a way to compute the sequence’s representation.

![scaled dot product attention](../assets/scaled-dot-product-attention.png)

Meanwhile, multi-head attention optimizes this algorithm by using multiple heads—each may learn to specialize in a particular sequence pattern to minimize the loss (e.g., grammar, syntax, and pronoun structure/omission, etc.)—and concatenating the knowledge at the end. Similar to the self-attention approach, the multi-head attention alternative, whose formula is displayed below, applies a non-linear Softmax function to the attention scores inside each head. These scores become weights that sum to 1.0.

![multi-head attention formula](../assets/multi-head-attention.png)

## Inputs

## Positional Encoding

To construct the self-attention and multi-head attention mechanisms described above, the Transformer Encoder and Decoder blocks ingest batches, decomposing each token sequence within each batch into three matrices: queries (Q), keys (K), and values (V). Of note, each block’s token sets remain interdependent upon those of the other. To understand the logic governing this process, one might envision each tokenized word to be represented by a similarity pairing (i.e., a dot product) produced from its own query and key vectors—qi and kj—each of which being row vectors with dimensions (dk). One row comprises one token sequence, a series of scores storing the sequence’s contextual meaning, technically referred to as a position-aware embedding. The similarity scores of the query matrix Q are then multiplied by those of the transposed key matrix (KT ) to produce (QKT ), which is then scaled through multiplication by a scaling factor (1/√dk), where dk represents the number of features per multi-head split, and then normalized via the softmax function (i.e., softmax(zi)). Paying consideration to the size of the training corpus, models m1b and m1c-1 are constructed with a vocabulary size of 15,000, a batch size of 512, embedding and latent dimensions of 256, and a total of 4 parallel attention heads. This results in a scaling factor of 1/√64, which produces a final prediction layer of shape (256, 15000). Thus, all 512 of the sequences within the batch are subsequently layered to form the multi-head attention matrices, 4D tensors of dimensions (512, 4, 20, 64).

## Evaluation

### Bilingual Evaluation Understudy (BLEU)

The industry standard for language evaluation measures translation using the Bilingual Evaluation Understudy metric (BLEU). As defined by Papineni et al. (2002), BLEU is designed to compare translations between machine-generated outputs to those of reference material based on overlap of 1-4 n-grams (i.e., matches) divided by the length of the machine-generated sequence. Additionally, BLEU uses a brevity penalty to punish shorter machine-generated outputs. Higher BLEU scores indicate higher similarity, with sacreBLEU scoring on a scale of 0-100. Three models were implemented throughout this project: my models at stage 1 (M1b) and stage 2 (M1c-1), as well as the pretrained Helsinki-NLP/opus-mt-it-en model (M2), sourced from Hugging Face (Tiedemann & Thottingal, 2020).
Metrics showed the M1b to be the highest-performing model, with a BLEU score of 75.6 against the M1c-1’s 74.7 and M2’s 73.1. This tracks, as M1b and M1c-1 were designed and trained using the dataset, whereas M2 acts as more of a generalist. With the from-scratch models being trained on the dataset, they are more likely to predict text that matches the reference. The M2, however, is shown to paraphrase, hurting its BLEU score. For example, if the Italian source states, “So a malapena nuotare,” the sentence’s translation according to the reference is “I can hardly swim.” Outputs show that M1b matched this translation exactly, while M2 output “I can barely swim.” The figure below provides a qualitative breakdown of where the model erred.

#### Qualitative Error Evaluation

| Italian                                           | Reference                                                    | Model Output                                           | What Happened?                                        |
| ------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------ | ----------------------------------------------------- |
| Grazie per essere venuta a trovarmi.              | Thank you very much for coming to see me.                    | M1b: Thanks for being found me.                        | Idiom translated word by word (trovare = “to find”) |
| Per lui finirla in un giorno sarebbe impossibile. | For him to finish it in a day would be impossible.           | M1b: For him over there someday it would be impossible | Wrong word sense                                      |
| La prigione corregge i criminali?                 | Does prison reform criminals?                                | M2: Prison corrects criminals?                         | Too literal; question structure lost                  |
| Suo fratello è sposato, ma non ha figli.         | His / Her brother is married, but he does not have children. | M2: His brother is married… .                         | The owner’s gender isn’t in the Italian             |

### Character n-gram F-score (chrF)

Alongside BLEU stands the character f-score (chrF), which measures character-level overlap as defined by Jurafsky & Martin (2021). Given that character-level overlap does not account for the order of word-level tokens, the chrF score relies upon F-score weighting and recall emphasis. This metric is designed to capture shared stems and roots among the tokens, making it robust to minor grammatical errors. Thus, a near-miss in an output, such as one that includes the word “playing” vs. “played,” would be partially penalized. Placing the chrF score into context, M1b showed the strongest performance with a score of 83.8, followed by both M1c-1 and M2, both of which reported scores of 83.1. All three models were scored on the same 5,000 held-out test sentences using greedy decoding. Both the model outputs and the references were lowercased and stripped of punctuation so that M2’s cased, punctuated output could be compared fairly against the from-scratch models. To test whether the differences could be due to chance, I used sacreBLEU’s paired bootstrap resampling (1,000 resamples), with M1b as the baseline.

#### Paired bootstrap results on 5,000 test sentences

| System                                       | chrF2 | BLEU |
| -------------------------------------------- | ----- | ---- |
| Baseline: italian-english-mt/results/m1b.txt | 83.8  | 75.6 |
| italian-english-mt/results/m1c1.txt          | 83.1  | 74.7 |
| italian-english-mt/results/m2.txt            | 83.1  | 73.1 |

Every difference from M1b was significant at p < 0.05. However, the bootstrap accounts only for variation in which test sentences were sampled, not for variation between training runs.

## Refinement

The initial training run indicates an interesting story. Metrics (depicted below) indicate that the best performance occurred at epoch 15, in which the model reported a validation accuracy of 0.9138 and a validation loss of 0.4225. Additionally, the model clearly overfits to the training data, given that as token accuracy continues to climb for both the training and validation data, loss on the validation data bottoms to 0.4225 at epoch 15 and then creeps back up to 0.4363 by epoch 25, all while continuing to improve on the training data.

![m1b accuracy loss curves](../assets/m1b-accuracy-loss-curves.png)

Thus, early stopping ended training at epoch 25, saving the 15th round as the strongest contender.
A review of M1b revealed that the reference code predates Keras 3, which silently dropped the encoder’s padding mask, so 32% of cross-attention went to padding. A one-line fix, `self.supports_masking = True`, dropped the misallocated cross-attention to 0% when training M1c-1. Contrary to expectation, the fix did not improve translation quality: M1c-1 scored chrF 83.1 and BLEU 74.7, compared with M1b’s 83.8 and 75.6 (p = 0.010 and 0.015). One hypothesis is that the padding positions carried summaries of the real words, which the decoder learned to use. However, each model was trained only once, so run-to-run variation cannot be ruled out; retraining both models with a second seed might settle the question.

## Strengths and Limitations

One of the most obvious limitations lies in the compilation of the dataset itself. Specifically, the authors of the dataset note a couple of their assumptions regarding the data’s integrity. Given that the dataset is crowdsourced, the authors inherently assume that the contributors were honest about their native language. Naturally, this gives way to the next assumption, which is that the sentences composed by these “native” speakers are trustworthy (ManyThings.org, 2026; Tatoeba Project, n.d.).
As noted by Stanford University researchers, word tokenization carries several strengths and limitations. While the tokenization of words can be simple and interpretable, this process poses the risk of some tokens being out-of-vocabulary, with respect to the fact that vocabulary is essentially hardcoded to n. Further, the character-level tokenization proves to be a reasonable solution to the OOV limitation, though it can prove much more difficult to embed. Thus, subword tokenization serves a happy medium in that it provides structure by learning the roots of the words presented in each sequence throughout the dataset. Two caveats to subword tokenization lie in the extra work required to apply this algorithm and the fact that efficiency is dependent upon the training corpus (Stanford Online, 2026). With respect to each of the aforementioned constraints, this Italian-to-English translation model capitalizes on a vocabulary of 15,000 (i.e., n = 15,000). In contrast to the 30,227 words in Italian, this means that the top 15,000 words cover 98.82% of the word occurrences. Given a vocabulary of 13,760 words for the target language (i.e., English), the current training parameters mitigate the possibility of out-of-vocabulary tokens on the English side for the M1b and M1c-1 models, though Italian words outside the top 15,000 still became unknown tokens. The pretrained M2 model largely avoids this limitation via subword tokenization.

## Future Considerations

With respect to the aforementioned limitations, research expansion considers several future steps. At a core level, this study focuses on data from the Tatoeba Project, which includes conversational Italian. Despite this being a respectable dataset on its own, research would benefit from testing the models on additional references that include other linguistic patterns. These patterns might be found in data retrieved from out-of-domain speech such as TED Talks and scholarly literature, which tellingly would include more technical vocabulary. Notably, the latter would likely contain more descriptive roots, akin to those known to define medical vocabulary. Further, the performance of the M2 model suggests research might also benefit from considering additional reference translations per sequence. This would credit valid paraphrases and likely raise M2’s BLEU score. Separately, the from-scratch models might benefit from additional blocks and attention heads, which would likely enable the model to attain a richer pattern analysis.

## References

Chollet, F., & Watson, M. (2025). Deep learning with Python (3rd ed.). Manning Publications.
Dalton, D. (2026). English-Spanish translation: Transformer [Jupyter notebook]. COMP 4531 Deep Learning, University of Denver.
Jurafsky, D., & Martin, J. H. (2021). Speech and language processing (3rd ed.) [Unpublished manuscript, draft of September 21, 2021]. Stanford University. https://web.stanford.edu/~jurafsky/slp3/
ManyThings.org. (2026). Tab-delimited bilingual sentence pairs: Italian–English (Version 2026-02-13) [Data set]. https://www.manythings.org/anki/
Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: A method for automatic evaluation of machine translation. In Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics (pp. 311–318). Association for Computational Linguistics. https://doi.org/10.3115/1073083.1073135
Stanford Online. (2026, September 28). Stanford CME295 Transformers & LLMs | Autumn 2026 | Lecture 1 - Transformers [Video]. YouTube. https://www.youtube.com/watch?v=114i2Kz-LZA
Tatoeba Project. (n.d.). Tatoeba: Collection of sentences and translations [Data set]. Retrieved November 6, 2026, from https://tatoeba.org/
TED. (2023, October 26). How to make learning as addictive as social media | Duolingo’s Luis von Ahn | TED [Video]. YouTube. https://www.youtube.com/watch?v=P6FORpg0KVo

Tiedemann, J., & Thottingal, S. (2020). OPUS-MT – Building open translation services for the world. In Proceedings of the 22nd Annual Conference of the European Association for Machine Translation (pp. 479–480). European Association for Machine Translation. https://aclanthology.org/2020.eamt-1.61

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In Advances in Neural Information Processing Systems (Vol. 30, pp. 5998–6008). Curran Associates, Inc. https://arxiv.org/abs/1706.03762
