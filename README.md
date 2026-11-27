# Italian -> English Translation Transformer

## Note

The Transformer architecture is adapted form the COMP 4531 course notebook and *Deep Learning with Python* (Chollet & Watson, 2025). Full credits, methodology and results are in the [research paper](docs/RESEARCH.md).

* Similar grammatical rules based on latin foundation

## Engineering Decisions 

memory growth: gpu check manages VRAM responsibly                                                                    

[Mini-batch gradient descent](https://www.geeksforgeeks.org/deep-learning/batch-size-in-neural-network/)
* batch_size: set to 512                                                                                
    * Higher values enable faster processing, but limit generalizability                                
              
### Configurations 

*italiano-inglese-translation-transformer.ipynb*

* vocab_size = 15000

    * Italian handles 30,227 distinct words. 
        * Top 15k cover 98.82% of all word occurrences
        * 16k covers 98.97% of all word occurrences
        * 20k covers 99.42% of all word occurrences
        * 15k covers the target side, given that English covers 14843 distinct words
        * The training split has 13,760 English entries, which is below the 15,000 cap. Thus, the model never needs to output as OOV word as [UNK].

* sequence_length = 20 (each word is a token)

    * Half of the sentences in each sequence are 5 words (tokens) or fewer
    * 99% are 12 or fewer
    * Less than 1% are greater than 20 tokens
        * As noted by [research Attention Is All You Need], attention compares every word with every other word, so higher sequence lengths are more costly
            * e.g.: (proposed_sentence_length^2 / current_sequence_length^2, where proposed_sentence_length == 40 tokens and current_sequence_length == 20 tokens) costs 4x as much, making it cost ineffective to cover the sentences with a sequence length higher than the chosen setting

* batch_size = 512

    * Decent size for stable learning and keeping 
    * *282k* training pairs / *512* batches = *550* steps per epoch

* validation_split = 0.15

    * The training data has 403,478 pairs. However, only 374,937 are unique Italian sentences                           
        * Of these, 28.5k pairs resuse an Italian reoccuring Italian sentence.                                          
        * The english-spanish-translation-transformer uses a row-by-row split; however, incorporating this architecture for the Italian dataset would result in leakage due to repeating sequences.
            * Example:
            * 'Suo fratello è sposato, ma non ha figli.' (Suo can be 'his' or 'her', and the model cannot distinguish; this represents both a data leakage and an error-analysis case.)

* [embed_dim = 256, latent_dim = 256, num_heads = 4] # kept same to monitor whether the language pair and data affects metrics, rather than architectural changes

* epochs = 30 # same as reference, which overfits at epoch 10; early stopping will probably end training before 30

* is_training = True

* seed = 415 # reproducibility

### Reference settings
*english-spanish-translation-transformer.ipynb*

vocab_size = 16000 # Vocabulary Size   
sequence_length = 20                   
batch_size = 512                       
validation_split = 0.15                
embed_dim = 256                        
latent_dim = 256                       
num_heads = 4                          
epochs = 30 # Number of Epochs to train
is_training = False                    
                                      
## Understanding

*italiano-inglese-translation-transformer.ipynb*

### Engineering

Analogy for the entire model: a small interpreter's office

The encoder ingests the Italian and takes notes on the lexicon while the decoder translates the Italian to English word-by-word. The configuration is the office's budget and rules.

*vocab_size*: 
    
    * analogy: size of the office dictionary. larger dictionary covers more words (larger bag), while words outside of the dictionary are considered out-of-bag (OOV)
    * formal definition: 

*sequence_length*:
    
    * analogy: the number of lines on each notecard. short lines leave space or padding; long lines get truncated.
    * formal definition:

*batch_size*:

    * analogy: how many practice sentences the interpreter grades before adjusting their learning technique. a larger batch size translates to steadier adjustments, but the whole batch must fit on the desk VRAM).                                                                       
    
    * dependent on hardware 
    * Laptop (5090 w/ 24GB of VRAM) is expected to outperform desktop (3080 w/ 10Gb of VRAM)

*validation_split*: 

    * analogy: proportion of questions split between practice quizzes and the final exam

*embed_dim*: 

    * analogy: number of traits describing each word on the index card. (e.g., is it a verb; is it plural; is it related to computer science, physics, geography; etc.)
    
*latent_dim*:

    *analogy*: the allotted space of the scratch pad for each word after attention. 
    * the *feed-forward width* in this code

*num_heads*:
     
    *analogy*: how many readers read the sequence simultaneously, with each head having a different focal point. one might track grammar while another tracks who-did-what

*epochs*: 

    *analogy*: the max number of semesters
    *early stopping*: advisor telling you to stop because your grades stopped improving several semesters prior, then restoring the transcript to the best score 
    * code: restore_best_weights=True

is_training:

    *analogy*: marks the training phase
    * False, the notebook runs end to end without overwriting the weights. Else, the notebook retrains.

seed = 415
    
    *analogy*: taking the training data and reshuffling it the exact same way, then dealing the cards in the same order for reproducibility
    * code: tf.keras.utils.set_random_seed(config.seed)

* [Self-attention](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/): 
    *analogy*: You are a token sequence wearing a name tag "I am a real estate agent" and entering a party with a query: "Let's talk money." Other partygoers have name key tags, one of which has a tag: "I am a banker" and associated value: "I offer expertise on money." You ignore the chef with irrelevant cooking advice and focus on the banker.
    Formal definition: intra-attention - mechanism that relates various positions of token sequence to infer a sequence representation (Vaswani et al., 2017)

* [Multi-head Attention](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/): 
    *analogy*: Similary to self-attention, but you (the token sequence) are cloned *k* times. Each of your clones has a different task: one studies grammar; another studies meaning; another studies pronouns; etc. The clones meet at the end to combine (concatenate) their knowledge for a richer understanding of the token sequence.
    Formal definition: linear projection of the aforementioned query, keys, and values into dimensions of dk, dk, and dv, respectively. Outputs from various subspaces are concatenated and projected again to infer final values.

![transformer architecture](assets/transformer_architecture_attention_is_all_you_need.png)

Transformer Architecture Explained according to [Figure 1, Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)

* [**Encoder**](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/):
    * Stack of *N* identical layers, with each layer decomposed into two sublayers.
    * **First layer**: a normalized multi-head mechanism of self-attention, where each sub-layer's input is added to its output (to prevent distortion of information with each layer)
    * **Second layer**: a feed-forward position that is fully connected (Vaswani et al., 2017)
    * Sublayers enclosed in residual connections

* [**Decoder**](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/):
    * Same stack of *N* identfical layers, with each layer decomposed into sublayers. However, the stack differs in that it contains an additional third sublayer decdicated to perfoming mult-head attention over the encoder stack's output
    * Sublayers enclosed in residual connections and completed with normalization
    * Masking added to the Decoder so that with each index, predictions for the current index are solely dependent on preceding indices 

### Metrics

[Bilingual Evaluation Understudy (BLEU)](https://www.geeksforgeeks.org/nlp/nlp-bleu-score-for-evaluating-neural-machine-translation-python/)

### Language

**Passato Prossimo**: discussing past events with ongoing consequences 
    * Ho dimenticato il telefono a casa.

**Trapassato Prossimo**: the past before the past. Quando sono arrivata al ristorante, i miei amici avevano gia ordinato. 
    * Formed using the imperfetto of avere/essere, followed by past participle main verb.
    * Quando ho accesso la televisione, il film era già iniziato.
        * Quando ho accesso la televisione (passato prossimo), il film era già iniziato. (trapassato prossimo)
    * Avevo mangiato (I had eaten)
    * Ero uscito (I had gone out)
    * Avevo giocato (I had played)
    * Ero caduta (I had fallen)

## Limitations

### Dataset assumptions
                                                                       
Participants of the *Tatoeba Project* have been honest about their reported *"native"*  
langauge.                                                                                                                                                                           
Owner of the dataset assumes that the sentences sourced from *"native"* speakers have a 
faultless degree of trustworthiness. 

Text Vectorization strips apostrophes, which mangles words such as articulated prepositions (e.g., dell'acqua and l'uomo) and adds to Italian vocabulary. Alternative routes might incldue replacing the apostrophe with a space. 
                                                                                        
## References

Chollet, F., & Watson, M. (2025). Deep learning with Python (3rd ed.). Manning Publications.
Dalton, D. (2026). English-Spanish translation: Transformer [Jupyter notebook]. COMP 4531 Deep Learning, University of Denver. 
Jurafsky, D., & Martin, J. H. (2021). Speech and language processing (3rd ed.) [Unpublished manuscript, draft of September 21, 
2021]. Stanford University. https://web.stanford.edu/~jurafsky/slp3/ 

ManyThings.org. (2026). Tab-delimited bilingual sentence pairs: Italian–English (Version 2026-02-13) [Data set]. https://www.manythings.org/anki/
Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: A method for automatic evaluation of machine translation. In Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics (pp. 311–318). Association for 
Computational Linguistics. https://doi.org/10.3115/1073083.1073135 
Stanford Online. (2026, September 28). Stanford CME295 Transformers & LLMs | Autumn 2026 | Lecture 1 - Transformers [Video]. 
YouTube. https://www.youtube.com/watch?v=114i2Kz-LZA 
Tatoeba Project. (n.d.). Tatoeba: Collection of sentences and translations [Data set]. Retrieved November 6, 2026, from https://
tatoeba.org/
TED. (2023, October 26). How to make learning as addictive as social media | Duolingo’s Luis von Ahn | TED [Video]. YouTube. 
https://www.youtube.com/watch?v=P6FORpg0KVo

Tiedemann, J., & Thottingal, S. (2020). OPUS-MT – Building open translation services for the world. In Proceedings of the 22nd 
Annual Conference of the European Association for Machine Translation (pp. 479–480). European Association for Machine Translation. 
https://aclanthology.org/2020.eamt-1.61 
 
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is 
all you need. In Advances in Neural Information Processing Systems (Vol. 30, pp. 5998–6008). Curran Associates, Inc. https://arxiv.
org/abs/1706.03762