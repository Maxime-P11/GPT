from datasets import load_dataset
import pickle
import time
import os
import torch

from create_vocab_BPE import tokenize



with open("dataset_tokenizer_python/token_vocab.pkl", "rb") as fp:
    tokens_vocab = pickle.load(fp)





def tokenize_batch(batch):
    tokenized = tokenize(list(batch["text"]), tokens_vocab, True)
    return {"tokens": tokenized}


if __name__ == "__main__":
    dataset = load_dataset("karpathy/tinystories-gpt4-clean", split="train")
    dataset.set_format(type="torch", columns=["tokens"], dtype=torch.int16)
    print("finished loading dataset")
    ti = time.time()

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=2048,
        num_proc=os.cpu_count(),
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )


    print(f"Finished tokenizing in {time.time() - ti:.3f}s")
    tokenized_dataset.save_to_disk("tokenized_dataset_train")


#print("finished tokenizing dataset")
#tokenized_dataset = [torch.tensor(tok, dtype=torch.int16) for tok in tokenized_dataset]
#torch.save(tokenized_dataset, "tokenized_dataset_train.pt")

#print("finished")
