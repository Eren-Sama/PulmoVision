import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_dim, config.mlp_dim)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.out = nn.Linear(config.mlp_dim, config.hidden_dim)

    def forward(self, x):
        x = F.gelu(self.dense(x))
        return self.out(self.dropout(x))


class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_dim % config.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.k_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.v_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim)

        dropout_rate = getattr(config, "attention_dropout_rate", config.dropout_rate)
        self.attn_dropout = nn.Dropout(dropout_rate)
        self.proj_dropout = nn.Dropout(dropout_rate)

    def _reshape_heads(self, x):
        batch_size, num_tokens, hidden_dim = x.shape
        x = x.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x):
        query = self._reshape_heads(self.q_proj(x))
        key = self._reshape_heads(self.k_proj(x))
        value = self._reshape_heads(self.v_proj(x))

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention_weights = torch.softmax(scores, dim=-1)
        attention_output = torch.matmul(self.attn_dropout(attention_weights), value)
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(x.shape[0], x.shape[1], -1)
        attention_output = self.out_proj(attention_output)
        return self.proj_dropout(attention_output), attention_weights


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention = SelfAttention(config)
        self.mlp = MLP(config)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.attention_weights = None

    def forward(self, x):
        n_x = self.norm1(x)
        attn_output, self.attention_weights = self.attention(n_x)
        x = x + attn_output
        return x + self.mlp(self.norm2(x))

class EncoderStack(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([Encoder(config) for _ in range(config.num_layers)])

    def forward(self, x):
        attention_weights = []
        for layer in self.layers:
            x = layer(x)
            attention_weights.append(layer.attention_weights)
        return x, attention_weights


class Patcher(nn.Module):
    def __init__(self, patch_size):
        super(Patcher, self).__init__()
        self.patch_size = patch_size

    def forward(self, images):
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Convert a single image to a batch

        batch_size, channels, height, width = images.size()
        patch_height, patch_width = self.patch_size

        # Calculate the number of patches in the height and width dimensions
        num_patches_height = height // patch_height
        num_patches_width = width // patch_width
        num_patches = num_patches_height * num_patches_width

        patches = images.unfold(2, patch_height, patch_height).unfold(3, patch_width, patch_width)
        patches = patches.contiguous().view(batch_size, channels, -1, patch_height, patch_width)
        patches = patches.permute(0, 2, 3, 4, 1).contiguous().view(batch_size, num_patches, -1)

        return patches


# Vision Transformer(VIT)
class VisionTransformerResNet(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.resnet = self.create_resnet(config.resnet_layers)
        self.resnet = self.resnet.to(config.device)
        self.positional_embedding_layer = nn.Embedding(config.num_patches+1, config.hidden_dim)
        self.positional_embedding_layer.weight.data.uniform_(0, 1)

        self.encoder = EncoderStack(config)  # Create multiple Encoder layers
        self.dense = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.final_layer = nn.Linear(config.hidden_dim, config.num_classes)
        self.device = config.device
        self.patch_embedding_linear = nn.Linear(config.final_resnet_output_dim, config.hidden_dim, bias=False).to(config.device)

    def create_resnet(self, n_layer):
        model = torchvision.models.resnet152(weights='ResNet152_Weights.IMAGENET1K_V1')
        return torch.nn.Sequential(*(list(model.children())[:-n_layer]))

    def create_patches(self, in_channels):
        batch, channel, height, width = in_channels.shape
        in_channels = in_channels.view(batch, height * width, channel)

        # Move in_channels to the same device as the model
        in_channels = in_channels.to(self.device)
        patch_embeddings = self.patch_embedding_linear(in_channels)

        # Add a learnable class token to the patch embeddings
        class_token = nn.Parameter(torch.zeros(batch, 1, patch_embeddings.shape[-1]))  # Learnable class token
        return torch.cat((class_token.to(self.device), patch_embeddings), dim=1)

    def build_positional_embedding(self, patch_embeddings):
        batch, patches, embed_dim = patch_embeddings.shape
        positions = torch.arange(0, patches).view(1, -1).repeat(batch, 1)
        return self.positional_embedding_layer(positions.to(self.device))

    def forward(self, x):
        features = self.resnet(x)
        patch_embeddings = self.create_patches(features)
        positional_embeddings = self.build_positional_embedding(patch_embeddings)
        patch_embeddings = patch_embeddings + positional_embeddings
        encoded_output, attention_weights_list = self.encoder(patch_embeddings)
        encoded_output = self.final_layer(self.dense(encoded_output))
        encoded_output, _ = encoded_output.max(dim=1)
        return encoded_output, attention_weights_list

class VisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_patches = config.num_patches
        self.positional_embedding_layer = nn.Embedding(config.num_patches, config.hidden_dim)
        self.positional_embedding_layer.weight.data.uniform_(0, 1)

        self.encoder = EncoderStack(config)
        self.dense = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.final_layer = nn.Linear(config.hidden_dim, 1)
        self.device = config.device
        self.patch_linear_proj = nn.Linear(config.patching_elements, config.hidden_dim, bias=False)
        self.patcher = Patcher((config.patch_size,config.patch_size))
        self.sigmoid = nn.Sigmoid()

    def create_patches(self, x):
        return self.patch_linear_proj(self.patcher(x))

    def build_positional_embedding(self, batch_size, device):
        positions = torch.arange(0, self.num_patches, device=device).view(1, -1)
        return self.positional_embedding_layer(positions).repeat(batch_size, 1, 1)
        
    def forward(self, x):
        batch_size = x.shape[0]
        patch_embeddings = self.create_patches(x)
        positional_embeddings = self.build_positional_embedding(batch_size, patch_embeddings.device)
        patch_embeddings = patch_embeddings + positional_embeddings
        encoded_output, attention_weights_list = self.encoder(patch_embeddings)
        encoded_output = encoded_output.mean(dim=1)
        encoded_output = self.final_layer(self.dense(encoded_output))
        encoded_output = self.sigmoid(encoded_output)
        encoded_output = encoded_output.view(batch_size, 1)
        return encoded_output, attention_weights_list


