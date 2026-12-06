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
 
Usage :
-Inference :
    lauching inference.py will print generated text starting with the token "Once upon a time, "
    if you want to change the starting token, change START_TOKEN, at line 12
    if you want to change the inference function, change inference method in the class GenerativePretrainedTransformer located in model/model.py
 

How to use :
- the model weights are in model_param.pt so for inference it as simple as 

If you want to train the model :
1) launch dataset_tokenizer_python/tokenize_dataset.py, it will create the dataset, it might take 1-4 hours depending on your processor.
2) then launch dataset_tokenizer_python/model_train_test_pair_builder.py to build training example, it should only take a few minutes
3) lauch model/model_train.py to train the model, you can quit with ctrl + C, and resume training later

If you want to change the vocabulary :
1) if you want to change the vocab function in c++ or use a different python version for tokenizing the dataset:
  - python BPE_tokenizer/setup.py build_ext --build-lib=dataset_tokenizer_python run this command while being into the .venv environnement, it will compile the c++, you need to have the pybind11 library in the .venv
2) then to update vocabulary after changing c++ or if you want to change vocab size :
  - launch dataset_tokenizer_python/create_vocab.py, it might take a while depending on the size of the subset you use
  - to change the size of the subset go into the file, and at line 8 change split="train[:8192]" to split="train[:SIZE_SUBSET]" where SIZE_SUBSET is the size of the subset you want, on this setting it takes around 1 hour

3) Once you updated vocabulary, in  inference.py at line 12 change START_TOKEN = 278 (wich is currently the token "Once upon a time, ") to the appropriate beggining token
