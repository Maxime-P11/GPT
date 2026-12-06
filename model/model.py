import torch
from torch import nn
import math

class InputEmbeddings(nn.Module):
    def __init__(self, vocab_size:int, d_model:int):
        super().__init__()

        self.d_model = d_model
        self.embeddings = nn.Embedding(vocab_size, d_model)
        
        nn.init.normal_(self.embeddings.weight, mean=0.0, std= 1/math.sqrt(d_model)) 

    def forward(self, x):
        return self.embeddings(x) * math.sqrt(self.d_model)

class OutputTiedWeights(nn.Module):
    def __init__(self, vocab_size:int, d_model:int, InputEmbeddings_instance:InputEmbeddings):
        super().__init__()

        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        #tie weights
        self.output_head.weight = InputEmbeddings_instance.embeddings.weight


    def forward(self, x):
        return self.output_head(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model:int, max_sequence_len:int, dropout: float = 0.1):
        super().__init__()

        assert d_model%2 == 0, f"d_model must be even but it is {d_model}"

        self.d_model = d_model
        self.max_seq_len = max_sequence_len
        self.dropout = nn.Dropout(p=dropout)


        lin_pos = torch.arange(0, max_sequence_len, dtype=torch.float)

        lin_i = torch.arange(0, d_model, 2, dtype=torch.float)/d_model
        lin_i = 10_000**lin_i

        grid_x, grid_y = torch.meshgrid(lin_pos, lin_i, indexing='ij')

        lin_final = grid_x/grid_y


        lin_sin = torch.sin(lin_final)
        lin_cos = torch.cos(lin_final)

        #sin(pos/10000^(2i/d_model)
        #cos(pos/10000^(2i/d_model)
        pos_ecoding = torch.stack((lin_sin, lin_cos), dim=2).view(max_sequence_len, d_model)

        self.register_buffer("postional_encoding", pos_ecoding)
        
    def forward(self, x):
        x = x + (self.postional_encoding[None, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)



class BasicNN_NoBias(nn.Module):
    def __init__(self, d_model:int, output_dim:int):
        super().__init__()
        self.fc = nn.Linear(d_model, output_dim, bias=False)

    def forward(self, x):
        return self.fc(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model:int, max_sequence_len:int, key_vector_dim:int):
        super().__init__()

        self.queryNN = BasicNN_NoBias(d_model, key_vector_dim)
        self.keyNN = BasicNN_NoBias(d_model, key_vector_dim)
        self.ValueNN = BasicNN_NoBias(d_model, key_vector_dim)
        
        #precompute square root even if the speed differenvce is not noticable
        self.sqrt_key_vector_dim = math.sqrt(key_vector_dim)


        maskX, maskY = torch.meshgrid(torch.arange(max_sequence_len), torch.arange(max_sequence_len), indexing='ij')

        #mask future tokens
        mask = torch.where((maskY-maskX)<=0, False, True)
        self.register_buffer("mask", mask)

        self.softmax = nn.Softmax(-1)

    def forward(self, x):

        query = self.queryNN(x)
        key = self.keyNN(x)

        #given two tensor of shape (batch, x, y) and (batch, x, y) 
        #create a tensor of shape (batch, x, x) where each cell 
        # is dot product of the two vector y1 and y2 or each possible pair of x1 and x2

        matrix = query @ key.transpose(-1, -2)
        matrix /= self.sqrt_key_vector_dim

        matrix = torch.masked_fill(matrix, self.mask[:x.shape[1], :x.shape[1]], float('-inf'))

        matrix = self.softmax(matrix)


        value = self.ValueNN(x)

        return matrix @ value

class MultiHeadedAttentionBlock(nn.Module):
    def __init__(self, d_model:int, max_sequence_len:int, num_heads:int):
        super().__init__()

        assert d_model%num_heads == 0, f"d_model must be divisible by num_heads or key_vector_dim will not be an interger but : d_model = {d_model} and num_heads = {num_heads}"

        self.self_attention_blocks = nn.ModuleList([
            SelfAttentionBlock(d_model, max_sequence_len, d_model//num_heads)
            for _ in range(num_heads)
                                      ])

        self.neural_network = BasicNN_NoBias(d_model, d_model)


    def forward(self, x):
        output = torch.cat(
            [model(x) for model in self.self_attention_blocks],
            dim=-1
        )
        return self.neural_network(output)



class MultiLayeredPerceptron(nn.Module):
    def __init__(self, d_model:int, hidden_dim:list[int]):
        super().__init__()
        all_dim = [d_model]+hidden_dim+[d_model]

        self.layers = nn.ModuleList([
            nn.Linear(all_dim[i], all_dim[i+1]) for i in range(len(all_dim) - 1)
            ])

        self.Gelu = nn.GELU()
    
    def forward(self, x):
        for i, linear_func in enumerate(self.layers):
            x = linear_func(x)
            if i != len(self.layers)-1:
                x = self.Gelu(x)

        return x



#this is the main class
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, 
                 vocab_size:int, 
                 d_model:int, 
                 max_sequence_len:int, 
                 num_heads:int, 
                 num_attention_block:int, 
                 hidden_dim:list[int], 
                 temperature:float = 1.0,
                 inference:bool = False):
        super().__init__()

        self.num_attention_block = num_attention_block

        self.attention_blocks = nn.ModuleList([
                    MultiHeadedAttentionBlock(d_model, max_sequence_len, num_heads)
                    for _ in range(num_attention_block)
                                              ])

        self.fcnn = nn.ModuleList([
                            MultiLayeredPerceptron(d_model, hidden_dim)
                            for _ in range(num_attention_block)
                                    ])

        self.layer_normalizer = nn.ModuleList([
                            nn.LayerNorm(d_model)
                            for _ in range(num_attention_block*2+1)
                                                ])



        self.input_embeddings = InputEmbeddings(vocab_size, d_model)
        self.positional_encodding = PositionalEncoding(d_model, max_sequence_len)

        self.output_embeddings = OutputTiedWeights(vocab_size, d_model, self.input_embeddings)
        self.temp = temperature

        self.inference = inference

    def forward(self, x):
        x = self.input_embeddings(x)
        x = self.positional_encodding(x)

        for i in range(self.num_attention_block):
            x = x + self.attention_blocks[i](
                self.layer_normalizer[2*i](x)
            )
            x = x + self.fcnn[i](
                self.layer_normalizer[2*i+1](x)
            )

        x = self.layer_normalizer[self.num_attention_block*2](x)

        x = self.output_embeddings(x)

        
        x = torch.softmax(x / self.temp, dim=-1)*self.inference + x*(1-self.inference)

        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GenerativePretrainedTransformer():
    def __init__(self, 
                 vocab_size:int, 
                 d_model:int, 
                 max_sequence_len:int, 
                 num_heads:int, 
                 num_attention_block:int, 
                 hidden_dim:list[int], 
                 temperature:float = 1.0,
                 lr = 1e-3):

        self.model = DecoderOnlyTransformer(vocab_size, 
                                            d_model,
                                            max_sequence_len,
                                            num_heads,
                                            num_attention_block,
                                            hidden_dim,
                                            temperature,
                                            False)

        self.optim = torch.optim.AdamW(self.model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

        self.loss_func = nn.CrossEntropyLoss()

        self.vocab_size = vocab_size
        self.max_sequence_len = max_sequence_len

    def train(self, data, targets):
        self.optim.zero_grad(set_to_none=True)
        
        output = self.model(data)
        


        loss = self.loss_func(output.reshape(-1, self.vocab_size), targets.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optim.step()

        return loss.item()


    def test(self, data, targets):
        #flatten output / targets to 2D to be compatible with CrossEntropyLoss
        output = self.model(data).view(-1, self.vocab_size)
        targets = nn.functional.one_hot(targets.view(-1), self.vocab_size).float()


        loss = self.loss_func(output, targets)
        return loss.item()


    def inference(self, current:torch.Tensor):
        self.model.inference = True


        probs = self.model(
            current[max(current.shape[0]-self.max_sequence_len, 0):].unsqueeze(0)
            ).squeeze(0)[-1]

        new_token = torch.multinomial(probs, num_samples=1)



        new_tensor = torch.cat((current, new_token))
        
        self.model.inference = False
        return new_tensor


    def save(self, epoch, best_loss, path_relative):
        checkpoint = {
            'epoch': epoch,
            'bestacc': best_loss,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
        }
    
        torch.save(checkpoint, path_relative)
    
    def load(self, path_relative):
        """load model and return (epoch, best accuracy)"""
        checkpoint = torch.load(path_relative)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optim.load_state_dict(checkpoint['optimizer_state_dict'])

        return (checkpoint['epoch'], checkpoint['bestacc'])