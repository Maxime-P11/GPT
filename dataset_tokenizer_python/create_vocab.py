from datasets import load_dataset
import pickle

from create_vocab_BPE import build_bpe_vocab

SIZE_VOCAB = 2048

dataset = load_dataset("karpathy/tinystories-gpt4-clean", split="train[:8192]")


tokens_vocab = build_bpe_vocab(list(dataset["text"]), SIZE_VOCAB)


with open("dataset_tokenizer_python/token_vocab.pkl", "wb") as fp:   #Pickling
    pickle.dump(tokens_vocab, fp)

print(tokens_vocab)
print(len(tokens_vocab))

print("finished creating vocab")
