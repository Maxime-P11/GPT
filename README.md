Transformer implementation
A transformer language model implemented in Python using PyTorch, with a custom BPE tokenizer implemented in C++ and integrated using pybind11.

Features :
- Transformer architecture implemented in pytorch
- multi_head attention block coded from scratch without : torch.nn.functional.scaled_dot_product_attention
- python/C++ integration with pybind11
- Datapreprocessing and tokenization
- Training of the model with the ability to resume interrupted training
- text generation and inference

Requirements :
- Python 3.13 (recommanded)
- Pytorch
- datasets from Hugging Face
- Pybind11 (optional if you only do inference)


Installation : 
- create a .venv environnement preferrably in python 3.13 (optional if you only do inference)
- add the following library :
    - torch
    - pybind11 
    - datasets
 

Inference :
    - lauching inference.py will print generated text starting with the token "Once upon a time, "
    - if you want to change the starting token, change START_TOKEN, at line 12
    - if you want to change the inference function, change inference method in the class GenerativePretrainedTransformer located in model/model.py
    - if you want to do something else with the data generated, it is stored in current_gen 

Training :
    - to train the model, first tokenize the dataset for that, launch dataset_tokenizer_python/tokenize_dataset.py, it might take 1-4 hours depending on your processor.
    - then launch dataset_tokenizer_python/model_train_test_pair_builder.py to build training example, it should only take a few minutes
    - then train the model lauch model/model_train.py
    - the model is saved when it prints : f"model saved at {PATH_RELATIVE}"
    - this line is printed whenever there is a new best test loss
    - you can quit the training at anytime by pressinc Ctrl + C
    - to resume just lauch the file again, if it succeded it will print : "loaded saved model", if a new model is created, it will print "created new model"
    - to start the training from scratch, delete model_param.pt


Custom Vocabulary:
    - if you want to change the vocab function in c++ or use a different python version for tokenizing the dataset, run this command into the .venv environnement: python BPE_tokenizer/setup.py build_ext --build-lib=dataset_tokenizer_python
    - to update vocabulary after changing c++ or if you want to change vocab size :
        - launch dataset_tokenizer_python/create_vocab.py, it might take a while depending on the size of the subset you use
        - to change the size of the subset go into the file, and at line 8 change split="train[:8192]" to split="train[:SIZE_SUBSET]" where SIZE_SUBSET is the size of the subset you want, on this setting it takes around 1 hour
        - Once you updated vocabulary, in  inference.py at line 12 change START_TOKEN = 278 (wich is currently the token "Once upon a time, ") to the appropriate beggining token


Model Architecture :
-currently it is traing with the following :
    - vocabulary size(vocab_size) = 2048
    - dimmension fo the embedding vector(d_model) = 128
    - context size(max_sequence_len) = 128
    - numbers of heads in the multihead attention block (num_heads) = 4
    - number of transformer block (num_attention_block) = 4
    - hidden dimension of the fully connected eural network(hidden_dim) = 512
    - learning rate(lr) = 0.001
    - temperature (temperature) = 0.6 (for inference only)

    - with the current settings, the model has 1,053,440 parameters
- if you want to change those hyperparameters :
      1) delete current model by deleting model_param.pt
      2) change those parameters both in model/model_train.py line 27 and in inference.py line 15
      3) if you changed vocab_size, you will have to retokenize dataset refer to Custom Vocabulary in README
      4) if you changed max_sequence_len, also change it in dataset_tokenizer_python/model_train_test_pair_builder line 14, and run the file
      5) restart training from scratch, refer to Training in README
  
  
