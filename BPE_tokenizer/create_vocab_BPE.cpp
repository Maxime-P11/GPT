#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <cstddef>

namespace py = pybind11;

std::vector<std::string> get_initial_vocab(){
    return {
        "z", "y", "x", "w", "v", "u", "t", "s", "r", "q", "p", "o", "n", 
        "m", "l", "k", "j", "i", "h", "g", "f", "e", "d", "c", "b", "a",
        "Z", "Y", "X", "W", "V", "U", "T", "S", "R", "Q", "P", "O", "N", 
        "M", "L", "K", "J", "I", "H", "G", "F", "E", "D", "C", "B", "A",
        "\n", " ", "!", "\"", "$", "'", ",", "-", ".", 
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "?"
    };
}


std::vector<std::string> slitToSingleCharStrings(const std::string& str) {
    std::vector<std::string> result;
    result.reserve(str.size());

    for (unsigned char c: str) {
        result.emplace_back(1, c);
    }

    return result;
}


void apply_merge(
    std::vector<std::string>& tokens,
    const std::string& left,
    const std::string& right
){
    std::vector<std::string> result;
    result.reserve(tokens.size());

    for (int i = 0; i < tokens.size();){
        if (i+1 <tokens.size() && tokens[i] == left && tokens[i+1] == right){
            result.push_back(left+right);
            i += 2;
        }
        else {
            result.push_back(std::move(tokens[i]));
            ++i;
        }
    }

    tokens = std::move(result);
}



std::vector<std::string> build_bpe_vocab(const std::vector<std::string>& dataset, int size_vocab) {
    
    std::vector<std::string> vocab = get_initial_vocab();
    int initial_vocab_size = (int)vocab.size();

    if (size_vocab < initial_vocab_size) {
        throw std::invalid_argument("size_vocab can not be smaller than initial vocabulary");
    }
    
    
    std::vector<std::vector<std::string>> tokens;    
    tokens.reserve(dataset.size());
    for (const std::string& str : dataset)
    {
        tokens.push_back(slitToSingleCharStrings(str));
    }
    

    

    for (int iter = 0; iter < size_vocab - initial_vocab_size - 1; ++iter)
    {   
        
        std::map<std::pair<std::string, std::string>, int> occurrences;


        for (const auto& sequence: tokens){
            for (int i = 0; i + 1<sequence.size(); ++i)
            {
                occurrences[{sequence[i], sequence[i+1]}]++;
            }
        }

        if (occurrences.empty()){
            break;
        }
        
        auto most_frequent = occurrences.begin();
        
        for (auto it = std::next(occurrences.begin()); it != occurrences.end(); ++it){
            if (it->second > most_frequent->second){
                most_frequent = it;
            }
        }

        const std::string& left = most_frequent->first.first;
        const std::string& right = most_frequent->first.second;
        
        for (auto& sequence : tokens) {
            apply_merge(sequence, left, right);
        }

        vocab.push_back(left + right);
    }

    vocab.push_back("<|EOS|>");
    
    return vocab;
}

std::vector<std::vector<int>> tokenize(const std::vector<std::string>& dataset, const std::vector<std::string>& token_vocab, bool add_EOS_token) {

    std::vector<std::vector<int>> tokens;
    tokens.reserve(dataset.size());

    std::unordered_map<std::string, int> token_id;
    token_id.reserve(token_vocab.size());

    for (int i = 0; i < token_vocab.size(); i++)
    {
        token_id.emplace(token_vocab[i], i);
    }
    

    int initial_vocab_size = (int)get_initial_vocab().size();


    for (const std::string& inputString : dataset){
       
        std::vector<std::string> tokens_txt = slitToSingleCharStrings(inputString);
        
        for (int i = initial_vocab_size; i < token_vocab.size(); i++)
        {   
            
            const std::string& merged_tok = token_vocab[i];

            for (int j = 0; j+1 < tokens_txt.size();)
            {
                if (tokens_txt[j]+tokens_txt[j+1] == merged_tok){
                    tokens_txt[j]+=tokens_txt[j+1];
                    tokens_txt.erase(tokens_txt.begin()+j+1);
                }
                else{
                    j++;
                }
            }
        }
        
        

        std::vector<int> tokens_sub;
        tokens_sub.reserve(tokens_txt.size());

        for (std::string& tok : tokens_txt){
            auto it = token_id.find(tok);
            if (it == token_id.end()){
                throw std::runtime_error("Token not found in vocabulary : "+tok);
            }

            tokens_sub.push_back(it->second);

        }

        if (add_EOS_token){
            tokens_sub.push_back((int)token_vocab.size()-1); /*"<|EOS|>"*/
        }
        
        tokens.push_back(tokens_sub);
    }

    return tokens;
}



PYBIND11_MODULE(create_vocab_BPE, m) {
    m.def("build_bpe_vocab", &build_bpe_vocab, "Build BPE vocab", py::arg("dataset"), py::arg("size_vocab"));
    m.def("tokenize", &tokenize, "tokenize", py::arg("dataset"), py::arg("token_vocab"), py::arg("add_EOS_token") = false);
}