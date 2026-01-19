from torch.optim.lr_scheduler import MultiStepLR
from torch.optim import Adam


def get_optimizer_and_lr(model, lr_features, lr_mlp, dataset_length, total_epochs, batch_size):
    # Define the optimizer with weight_decay for MLP parameters (NTC alignment)
    optimizer = Adam([
        {'params': model.features.parameters(), 'lr': lr_features},
        {'params': model.mlp.parameters(), 'lr': lr_mlp, 'weight_decay': 1e-5}
    ])
    
    # Calculate total steps for milestone computation
    steps_per_epoch = dataset_length // batch_size + (1 if dataset_length % batch_size else 0)
    total_steps = total_epochs * steps_per_epoch
    
    # Use MultiStepLR with milestones at 50%, 75%, 90% of training
    # gamma=0.3 means learning rate is multiplied by 0.3 at each milestone
    milestones = [
        int(total_steps * 0.5),
        int(total_steps * 0.75),
        int(total_steps * 0.9)
    ]
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.3)
    
    return optimizer, scheduler
