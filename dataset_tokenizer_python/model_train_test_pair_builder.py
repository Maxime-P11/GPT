import pickle
import torch
from torch.utils.data import TensorDataset
from datasets import load_from_disk
from os import cpu_count




def concat_batch(batch):
    return {"tokens": [torch.cat(batch["tokens"], dim=0)]}


if __name__ == "__main__":
    MAX_SEQUENCE_LEN = 128

    TEST_SIZE_SPLIT = 0.1


    ds = load_from_disk("tokenized_dataset_train")
    ds.set_format(type="torch", columns=["tokens"], dtype=torch.int16)

    concat_ds = ds.map(
            concat_batch,
            batched=True,
            batch_size=4096,
            num_proc=cpu_count(),
            remove_columns=ds.column_names,
            desc="concatonating dataset"
        )


    concat_ds = torch.cat(list(concat_ds["tokens"]), axis=0)

    input_ds = torch.stack(torch.split(concat_ds[:-1], MAX_SEQUENCE_LEN)[:-1]).to(torch.int32) #discard last since incomplete
    target_ds = torch.stack(torch.split(concat_ds[1:], MAX_SEQUENCE_LEN)[:-1]).to(torch.int64)

    
    test_size = int(TEST_SIZE_SPLIT * input_ds.shape[0])

    #since generation is random no need for random_split
    train_dataset = TensorDataset(input_ds[test_size:], target_ds[test_size:])
    test_dataset = TensorDataset(input_ds[:test_size], target_ds[:test_size])

    torch.save((train_dataset, test_dataset), "train_test_dataset.pt")
