import torch
from utils.optimizing.Cosine_LR import CosineAnnealingWarmupRestarts

def SchedulerLoader(
    scheduler_name,
    learning_rate,
    lr_decay_factor,
    optimizer,
    nepochs,
    nsteps=None,
    gradient_accumulation_steps = 1,
    dataloader = None
):
    
    match scheduler_name:
        
        case 'batch_cosine_warmup':
            if not nsteps:
                nsteps = (dataloader.nits_expected // gradient_accumulation_steps) * nepochs
            else:
                nsteps = nsteps // gradient_accumulation_steps
            scheduler = CosineAnnealingWarmupRestarts(
                optimizer, 
                first_cycle_steps=nsteps, 
                max_lr = learning_rate, 
                min_lr = learning_rate * lr_decay_factor, 
                warmup_steps = dataloader.nits_expected,
            )
            batch_lr = True
        
        case "epoch_lin_decay":
            lr_epochs = max(1, int(nepochs * 0.3))
            lr_rate = lr_decay_factor ** (1.0 / lr_epochs)
            mil = list(range(nepochs - lr_epochs, nepochs))
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, 
                milestones = mil, 
                gamma = lr_rate
            )
            batch_lr = False
        
        case "batch_lin_decay":
            if not nsteps:
                nsteps = (dataloader.nits_expected // gradient_accumulation_steps) * nepochs
            else:
                nsteps = nsteps // gradient_accumulation_steps
            lr_epochs = max(1, int(nsteps * 0.3))
            lr_rate = lr_decay_factor ** (1.0 / lr_epochs)
            mil = list(range(nsteps - lr_epochs, nsteps))
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones = mil, 
                gamma = lr_rate
            )
            batch_lr = True

        case "batch_exp_decay":
            if not nsteps:
                nsteps = (dataloader.nits_expected // gradient_accumulation_steps) * nepochs
            else:
                nsteps = nsteps // gradient_accumulation_steps
            lr_epochs = max(1, int(nsteps * 0.3))  # decay over last 30% of steps
            lr_rate = lr_decay_factor ** (1.0 / lr_epochs)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda step: lr_rate ** max(0, step - (nsteps - lr_epochs))
                if step >= (nsteps - lr_epochs) else 1.0
            )
            batch_lr = True

        
        case _:
            raise NotImplementedError
    
    return scheduler, batch_lr