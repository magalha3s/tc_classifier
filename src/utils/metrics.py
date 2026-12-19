import torchmetrics.classification as tmc
import numpy as np

class Measure():
    """Class used to store and measure data about the training procress"""


    def __init__(self,
                 id: int, 
                 thresholds: int) -> None:
        
        self.thresholds = np.linspace(start = 0,
                                      stop = 1,
                                      num = thresholds,
                                      dtype = float)

        self.id = id
        self.recall = {threshold: tmc.BinaryRecall(threshold) for threshold in self.thresholds}

        