################
# Train Config #
################
ENCODER_CONFIG = {
    'hidden_dim': 512,
    'input_pcd_dim': 384,
    'embed_dim': 384, # 256,
    'num_layers': 5,
    'num_heads': 8,
    'dropout_rate': 0.1
}
DECODER_CONFIG = {
    'hidden_dim': 512,
    'input_dim': 384,
    'embed_dim': 256,
    'num_layers': 6,
    'num_heads': 8,
    'dropout_rate': 0.1
}
CODE_CONFIG = {
    'hidden_dim': 512,
    'embed_dim': 256,
    'num_layers': 6,
    'num_heads': 8,
    'dropout_rate': 0.1
}
AUG_RANGE = 2 # or 1
MASK_RATIO_LOW = 0.0
MASK_RATIO_HIGH = 1.0



#################
# Sample Config #
#################
code_top_p_sample = 0.98
code_top_p_eval = 1.0
cad_top_p_sample = 0.5  # nucleus sampling has better visual quality
cad_top_p_eval = 1.0 # simply sample based on the distribution
RANDOM_SAMPLE_TOTAL = 1000  # visualize 1000 randomly generated samples
RANDOM_SAMPLE_BS = 32
RANDOM_EVAL_TOTAL = 15000 # need more generated data for evaluation purpose
RANDOM_EVAL_BS = 1024
