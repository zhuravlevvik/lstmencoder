import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import time
import math
import contextlib
import os
import hashlib

from ArithmeticCoder import ArithmeticEncoder, ArithmeticDecoder, BitOutputStream, BitInputStream

torch.manual_seed(1234)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# The batch size for training
batch_size = 256
# The sequence length for training
seq_length = 8
# The number of units in GRU layer
rnn_units = 256
# The size of the embedding layer
embedding_size = 128
# The initial learning rate for optimizer
start_learning_rate = 0.005
# The mode for the program, "compress", "decompress", "both"
mode = 'both'

path_to_file = "data/enwik5"
path_to_compressed = path_to_file + "_compressed.dat"
path_to_decompressed = path_to_file + "_decompressed.dat"


class GRUModel(nn.Module):
    
    def __init__(self, vocab_size: int):
        super(GRUModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        
        self.gru = nn.GRU(embedding_size, rnn_units, batch_first=True)
        
        self.dense = nn.Linear(rnn_units, vocab_size)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.xavier_uniform_(param.data)
    
    def forward(self, seq_input, states):
        embedding = self.embedding(seq_input) 
        
        skip_connections = []
        new_states = []
        
        gru_out, h = self.gru(embedding, states[0])
        skip_connections.append(gru_out)
        new_states.append(h)
        
        last_timesteps = []
        for skip_conn in skip_connections:
            last_timestep = skip_conn[:, seq_length - 1, :] 
            last_timesteps.append(last_timestep)
        
        layer_input = last_timesteps[0]
        
        dense_out = self.dense(layer_input)
        predictions = nn.functional.softmax(dense_out, dim=1)
        
        return predictions, dense_out, new_states


def build_model(vocab_size: int) -> nn.Module:
    model = GRUModel(vocab_size)
    return model


def get_symbol(index, length, freq, coder, compress, data):
    """Runs arithmetic coding and returns the next symbol.

    Args:
        index: Int, position of the symbol in the file.
        length: Int, size limit of the file.
        freq: ndarray, predicted symbol probabilities.
        coder: this is the arithmetic coder.
        compress: Boolean, True if compressing, False if decompressing.
        data: List containing each symbol in the file.

    Returns:
        The next symbol, or 0 if "index" is over the file size limit.
    """
    symbol = 0
    if index < length:
        if compress:
            symbol = data[index]
            coder.write(freq, symbol)
        else:
            symbol = coder.read(freq)
            data[index] = symbol
    return symbol


def train(pos, seq_input, length, vocab_size, coder, model, optimizer, compress,
          data, states):
    """Runs one training step.

    Args:
        pos: Int, position in the file for the current symbol for the *first* batch.
        seq_input: Tensor, containing the last seq_length inputs for the model.
        length: Int, size limit of the file.
        vocab_size: Int, size of the vocabulary.
        coder: this is the arithmetic coder.
        model: the model to generate predictions.
        optimizer: optimizer used to train the model.
        compress: Boolean, True if compressing, False if decompressing.
        data: List containing each symbol in the file.
        states: List containing state information for the layers of the model.

    Returns:
        seq_input: Tensor, containing the last seq_length inputs for the model.
        cross_entropy: cross entropy numerator.
        denom: cross entropy denominator.
    """
    loss = cross_entropy = denom = 0
    split = math.ceil(length / batch_size)
    
    current_states = states.pop(0)

    model.train()
    optimizer.zero_grad()
    
    predictions, logits, new_states = model(seq_input, current_states)
    detached_states = [h.detach() for h in new_states]
    states.append(detached_states)
    
    p = predictions.detach().cpu().numpy()
    symbols = []
    mask = []
    
    for i in range(batch_size):
        # The "10000000" is used to convert floats into large integers (since
        # the arithmetic coder works on integers).
        freq = np.cumsum(p[i] * 10000000 + 1)
        index = pos + 1 + i * split
        symbol = get_symbol(index, length, freq, coder, compress, data)
        symbols.append(symbol)
        if index < length:
            prob = p[i][symbol]
            if prob <= 0:
                # Set a small value to avoid error with log2.
                prob = 0.000001
            cross_entropy += math.log2(prob)
            denom += 1
            mask.append(1.0)
        else:
            mask.append(0.0)
    
    device = logits.device
    mask_tensor = torch.tensor(mask, dtype=torch.float32, device=device)
    symbols_tensor = torch.tensor(symbols, dtype=torch.long, device=device)
    
    criterion = nn.CrossEntropyLoss(reduction='none')
    loss_per_sample = criterion(logits, symbols_tensor) * mask_tensor
    loss = loss_per_sample.mean()
    
    # Remove the oldest input and append the new one.
    new_symbols_tensor = torch.tensor(symbols, dtype=torch.long, device=seq_input.device).unsqueeze(1)
    seq_input = torch.cat([seq_input[:, 1:], new_symbols_tensor], dim=1)
    
    # Run the backwards pass to update model weights.
    loss.backward()
    
    # Gradient clipping to make training more robust.
    torch.nn.utils.clip_grad_norm_(model.parameters(), 4)
    
    optimizer.step()
    
    return (seq_input, cross_entropy, denom)


def reset_seed():
    """Initializes various random seeds to help with determinism."""
    SEED = 1234
    os.environ['PYTHONHASHSEED'] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)


def process(compress, length, vocab_size, coder, data):
    """This runs compression/decompression.

    Args:
        compress: Boolean, True if compressing, False if decompressing.
        length: Int, size limit of the file.
        vocab_size: Int, size of the vocabulary.
        coder: this is the arithmetic coder.
        data: List containing each symbol in the file.
    """
    start = time.time()
    reset_seed()
    model = build_model(vocab_size=vocab_size)
    
    # Print model summary (simplified)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params} total, {trainable_params} trainable")

    # Try to split the file into equal size pieces for the different batches. The
    # last batch may have fewer characters if the file can't be split equally.
    split = math.ceil(length / batch_size)

    optimizer = optim.Adam(
        model.parameters(),
        lr=start_learning_rate,
        betas=(0.0, 0.9999),
        eps=1e-5
    )
    
    scheduler = optim.lr_scheduler.PolynomialLR(
        optimizer,
        total_iters=split,
        power=0.95,
    )

    # Use a uniform distribution for predicting the first batch of symbols. The
    # "10000000" is used to convert floats into large integers (since the
    # arithmetic coder works on integers).
    freq = np.cumsum(np.full(vocab_size, (1.0 / vocab_size)) * 10000000 + 1)
    # Construct the first set of input characters for training.
    symbols = []
    for i in range(batch_size):
        symbols.append(get_symbol(i*split, length, freq, coder, compress, data))
    seq_input = torch.tensor(symbols, dtype=torch.long).unsqueeze(1).repeat(1, seq_length)
    
    pos = cross_entropy = denom = 0
    template = '{:0.2f}%\tcross entropy: {:0.2f}\ttime: {:0.2f}'
    
    states = []
    for i in range(seq_length):
        layer_states = []
        h = torch.zeros(1, batch_size, rnn_units, dtype=torch.float32)
        layer_states.append(h)
        states.append(layer_states)
    
    while pos < split:
        seq_input, ce, d = train(pos, seq_input, length, vocab_size, coder, model,
                                 optimizer, compress, data, states)
        cross_entropy += ce
        denom += d
        pos += 1
        scheduler.step()
        if pos % 5 == 0:
            percentage = 100 * pos / split
            if percentage >= 100:
                continue
            print(template.format(percentage, -cross_entropy / denom, time.time() - start))
    if compress:
        coder.finish()
    print(template.format(100, -cross_entropy / length, time.time() - start))


def compession():
    # int_list will contain the characters of the file.
    int_list = []
    text = open(path_to_file, 'rb').read()
    vocab = sorted(set(text))
    vocab_size = len(vocab)
    # Creating a mapping from unique characters to indexes.
    char2idx = {u: i for i, u in enumerate(vocab)}
    for idx, c in enumerate(text):
        int_list.append(char2idx[c])

    # Round up to a multiple of 8 to improve performance.
    vocab_size = math.ceil(vocab_size/8) * 8
    file_len = len(int_list)
    print('Length of file: {} symbols'.format(file_len))
    print('Vocabulary size: {}'.format(vocab_size))

    with open(path_to_compressed, "wb") as out, contextlib.closing(BitOutputStream(out)) as bitout:
        length = len(int_list)
        # Write the original file length to the compressed file header.
        out.write(length.to_bytes(5, byteorder='big', signed=False))
        # Write 256 bits to the compressed file header to keep track of the vocabulary.
        for i in range(256):
            if i in char2idx:
                bitout.write(1)
            else:
                bitout.write(0)
        enc = ArithmeticEncoder(32, bitout)
        process(True, length, vocab_size, enc, int_list)


def decompression():
    with open(path_to_compressed, "rb") as inp, open(path_to_decompressed, "wb") as out:
        # Read the original file size from the header.
        length = int.from_bytes(inp.read()[:5], byteorder='big')
        inp.seek(5)
        # Create a list to store the file characters.
        output = [0] * length
        bitin = BitInputStream(inp)

        # Get the vocabulary from the file header.
        vocab = []
        for i in range(256):
            if bitin.read():
                vocab.append(i)
        vocab_size = len(vocab)
        # Round up to a multiple of 8 to improve performance.
        vocab_size = math.ceil(vocab_size/8) * 8
        dec = ArithmeticDecoder(32, bitin)
        process(False, length, vocab_size, dec, output)
        # The decompressed data is stored in the "output" list. We can now write the
        # data to file (based on the type of preprocessing used).

        # Convert indexes back to the original characters.
        idx2char = np.array(vocab)
        for i in range(length):
            out.write(bytes((idx2char[output[i]],)))


def main():
    start = time.time()
    if mode == 'compress' or mode == 'both':
        compession()
        print(f"Original size: {os.path.getsize(path_to_file)} bytes")
        print(f"Compressed size: {os.path.getsize(path_to_compressed)} bytes")
        print("Compression ratio:", os.path.getsize(path_to_file)/os.path.getsize(path_to_compressed))
    if mode == 'decompress' or mode == 'both':
        decompression()
        hash_dec = hashlib.md5(open(path_to_decompressed, 'rb').read()).hexdigest()
        hash_orig = hashlib.md5(open(path_to_file, 'rb').read()).hexdigest()
        assert hash_dec == hash_orig
    print("Time spent: ", time.time() - start)


if __name__ == '__main__':
    main()
