from model import GenerativePretrainedTransformer
from pickle import load

import torch
from torch.utils.data import DataLoader

from os import path

BATCH_SIZE = 32
PRINT_EVERY_X = 64

TEST_EVERY_X = 512
NUM_BATCH_PER_TEST = 64

with open("dataset_tokenizer_python/token_vocab.pkl", "rb") as fp:
    vocab_size = len(load(fp))


train_ds, test_ds = torch.load("train_test_dataset.pt", weights_only=False)


loaders={'train':DataLoader(dataset=train_ds, batch_size=BATCH_SIZE, shuffle=True),
         'test' :DataLoader(dataset=test_ds,  batch_size=BATCH_SIZE, shuffle=False)}



gpt = GenerativePretrainedTransformer(
    vocab_size = vocab_size,
    d_model = 128, 
    max_sequence_len = 128, 
    num_heads = 4, 
    num_attention_block = 4,
    hidden_dim = [512],
    lr = 1e-3
)

print(f"num parameters : {gpt.model.count_parameters():,}")


PATH_RELATIVE = "model_param.pt"



if path.exists(path.abspath(PATH_RELATIVE)):
    epoch, best_loss = gpt.load(PATH_RELATIVE)
    print("loaded saved model")
else:
    epoch = 0
    best_loss = float('inf')
    print("created new model")



test_iter_ds = iter(loaders['test'])

print("beginning training")

while True:
    gpt.model.train()
    train_loss = 0
    last_loss = 0

    for i, (inputs, targets) in enumerate(loaders['train']):
        train_loss += gpt.train(inputs, targets)

        if i % PRINT_EVERY_X == PRINT_EVERY_X-1:
            print(f"epoch : {epoch}, sub_epoch : {i/len(loaders['train']):%}, loss = {(train_loss - last_loss)/PRINT_EVERY_X:5f}, loss since start of epoch : {train_loss/i:5f}")
            last_loss = train_loss


        if i % TEST_EVERY_X == TEST_EVERY_X-1:
            gpt.model.eval()

            test_loss = 0.0

            with torch.no_grad():
                for _ in range(NUM_BATCH_PER_TEST):
                    try:
                        test_inputs, test_targets = next(test_iter_ds)
                    except StopIteration:
                        test_iter_ds = iter(loaders['test'])
                        test_inputs, test_targets = next(test_iter_ds)

                    test_loss += gpt.test(test_inputs, test_targets)

                test_loss/=NUM_BATCH_PER_TEST

            print(f"epoch : {epoch}, sub_epoch : {i/len(loaders['train']):%}, test_loss = {test_loss:5f}")

            if (test_loss < best_loss):
                gpt.save(epoch, best_loss, PATH_RELATIVE)
                best_loss = test_loss
                print(f"model saved at {PATH_RELATIVE}")


            gpt.model.train()


    train_loss /= len(loaders['train'])
    print(f"epoch : {epoch}, loss = {train_loss}")

    epoch += 1