# CUVIS.AI glossary

The words of the CUVIS.AI framework: cuvis-ai, cuvis-ai-core and cuvis-ai-schemas use them in prose, docs and
new names. Existing code names stay as they are.

## Language

### Recordings

**Session**:
A cu3s recording: frames saved together in one file, as the SDK and the app name it.
_Avoid_: recording file, measurement file

**Frame**:
One hyperspectral image at one moment, from a session or from the live camera.
_Avoid_: measurement

**Cube**:
The data of one frame: a value for every pixel in every band.
_Avoid_: hypercube, image (for the data)

**Band**:
A narrow range of wavelengths the camera measures, named by its centre wavelength.
_Avoid_: wavelength (for the band itself)

**Channel**:
One plane of a cube or an image, counted by its position. A measured band is one channel; a node that mixes
bands makes channels that are not bands.
_Avoid_: band (for a mixed channel)

### Data

**Dataset**:
A collection of recordings or other files, with their annotation and splits when it has them, that a data
module reads.
_Avoid_: data module, universe (for the collection)

**Data module**:
What prepares data and serves it to training and inference; where it can, it lists its universe. A plugin
can offer one.
_Avoid_: data loader, dataset (for the reader)

**Sample**:
One item a data module serves: a frame or a whole file, with its labels when it has them.

**Reference value**:
A quantity measured for a sample by another method, such as the protein content from the laboratory, that a
regression learns to predict. A sample can have several. In code it arrives on the port `target`.
_Avoid_: label, ground truth, target (in prose)

**Universe**:
Every sample a data module lists, before any split.
_Avoid_: dataset (for the sample set), pool

**Split**:
The samples one stage of training or evaluation uses: training, validation, test or prediction.
_Avoid_: subset, partition

**Selector**:
A rule that picks samples from the universe, for example by file index or tag. A split is built from selectors.

**Baked split**:
A split written out as the concrete files or samples it picked, so it no longer depends on the rule that
chose them.

**Fold**:
A numbered part of the training split. A fit that chooses a hyperparameter holds folds out, one after the other
or a fixed set, and compares the candidates on them.
_Avoid_: split (for a part of the training split)

### Pipelines and nodes

**Node**:
One processing step of a pipeline, with typed input and output ports.
_Avoid_: operator, block, module, layer

**Port**:
A named, typed input or output of a node.
_Avoid_: pin, socket, slot

**Variadic port**:
An input port that takes any number of connections.

**Connection**:
The link from one node's output port to another node's input port.
_Avoid_: edge, wire

**Pipeline**:
Nodes and the connections between them, run as one directed graph without cycles.
_Avoid_: graph (for the pipeline), workflow, flow

**Pipeline config**:
The file that describes a pipeline: its nodes with their hyperparameters, their connections and the plugins
it needs.
_Avoid_: recipe, graph file

**Hyperparameter**:
A setting of a node, given when the node is built. Gradient training does not change it; threshold
calibration can set a decider's thresholds.
_Avoid_: parameter (alone), argument, setting

**Hyperparameter spec**:
What a plugin manifest publishes about one hyperparameter: its name, type, default and description, readable
without importing the node.
_Avoid_: param spec, parameter schema

**Execution stage**:
When a node runs: in training, validation, testing, inference, or in all of them.
_Avoid_: phase, mode, stage (alone)

**Module mode**:
Whether a PyTorch module runs in training or in evaluation mode; it decides what BatchNorm and dropout do on a
forward.
_Avoid_: training flag, eval state

**Built-in node**:
A node that ships with cuvis-ai or cuvis-ai-core, not with a separately installed plugin.
_Avoid_: core node

**Preset**:
A ready-to-run pipeline config or trainrun that ships with cuvis-ai or a plugin.
_Avoid_: bundled pipeline, template, default pipeline

**View preset**:
A preset that CUVIS.NEXT runs on the frame a view shows; it reads no session and writes no file.

### Plugins

**Plugin**:
A package of nodes or data modules that a pipeline names and a plugin manifest declares. Most are installed
separately; cuvis-ai declares its own nodes as one too.
_Avoid_: extension, add-on

**Plugin manifest**:
The file that declares one plugin: its name, where its code comes from and its capabilities.
_Avoid_: plugin config, catalog

**Capability**:
One node or data module a plugin manifest offers.
_Avoid_: node catalog

**Plugin copy**:
A node a plugin ships that does what a built-in node of the same name does, with the same hyperparameters
and ports. A pipeline moves from a plugin copy to the built-in by changing its class path and its `plugins:`
list; its hyperparameters and connections stay. A plugin node takes a built-in node's class name only as a
plugin copy, until the plugin release that drops it.
_Avoid_: duplicate, legacy node, shim

**Pinned tag**:
The release tag of a plugin that its plugin manifest names; the plugin's code is installed from that tag.
_Avoid_: pin (as a noun), version, ref

**Catalog**:
The nodes and data modules one server session offers: cuvis-ai-core's own plus those of the plugins its
client registered.
_Avoid_: catalog (for the plugins directory, a manifest's list, the weights list or the node library)

### Training

**Trainrun**:
The config of one training: it names the pipeline and its data and, when they apply, the training config,
the threshold calibration and the nodes that are losses, metrics or frozen.
_Avoid_: experiment, training run (for the config), run config

**Training config**:
The gradient-training part of a trainrun: optimizer, scheduler, callbacks and trainer settings.
_Avoid_: training settings, trainer config

**Two-phase training**:
Statistical initialization followed by gradient training.

**Statistical initialization**:
Fitting the statistical state of nodes from the training data, node by node in pipeline order and without
gradients.
_Avoid_: statistical training, fit (in prose), phase 1

**Latent component**:
A weighted sum of the channels that partial least squares builds for its covariance with the reference values; the
regression then runs on a few of them instead of on every channel.
_Avoid_: latent variable, factor, principal component (built for the variance of the spectra alone)

**Gradient training**:
Training the trainable parameters of a pipeline by gradient descent on its loss nodes.
_Avoid_: phase 2, fine-tuning

**Trainable parameter**:
A value of a node that gradient training learns.
_Avoid_: hyperparameter, parameter (alone)

**Loss node**:
A node whose output gradient training minimizes.

**Metric node**:
A node that reports a quantity about a pipeline's output, often against the labels; nothing is trained on
it.

**Evaluation pass**:
One run of a pipeline over a split in evaluation mode and without gradients; its metric nodes start cleared and
report that split's metrics.
_Avoid_: validation run, eval loop

**Post-fit steps**:
What a training runs after the fit: the restore of the best checkpoint (after gradient training), the threshold
calibration and the evaluation passes of the validation and test splits.
_Avoid_: post-processing, calibration phase

**Monitored metric**:
The logged quantity a callback such as early stopping, the model checkpoint or a plateau scheduler watches;
each names its own.
_Avoid_: monitor (alone)

**Checkpoint**:
A saved copy of a pipeline's trained state during gradient training.
_Avoid_: snapshot, weights file

**Best checkpoint**:
The checkpoint with the best value of the monitored metric.

**Model checkpoint**:
The callback that saves checkpoints during gradient training and keeps the best ones.
_Avoid_: checkpoint (for the callback)

**Logger**:
Where gradient training writes its curves for people to read, such as TensorBoard.
_Avoid_: monitor

**Learning-rate warm-up**:
Raising the learning rate from a low start over the first epochs of gradient training.
_Avoid_: warm-up (alone), decay warm-up

**Live weights**:
The weights the optimizer changes at every step.
_Avoid_: regular weights, current model, online weights

**Weight averaging**:
Keeping a running average of the live weights during training, next to them, without feeding it back into
training.
_Avoid_: EMA weight decay, model EMA, shadow model

**Exponential moving average (EMA)**:
The weight averaging method in which every update moves the averaged weights toward the live weights by the
share 1 - decay; decay warm-up changes that share over the first updates.
_Avoid_: momentum

**Averaged weights**:
The weights that weight averaging keeps.
_Avoid_: shadow, EMA model, EMA stream, average model

**Decay**:
The share of the previous averaged weights an EMA update keeps.
_Avoid_: momentum, weight decay

**Decay warm-up**:
Starting the decay low and raising it toward its set value over the first updates, so the averaged weights
do not stay near the starting weights.
_Avoid_: tau (in prose), EMA ramp

**Weight decay**:
The optimizer's penalty that pulls weights toward zero at every step.
_Avoid_: decay (alone), L2

**Learning-rate group**:
A set of trainable parameters that a node trains at its own learning rate and, if the group sets it, its own
weight decay.
_Avoid_: layer-specific LR, per-layer LR, param group (in prose)

### Anomaly detection

**Scores**:
How anomalous each pixel of a frame is.
_Avoid_: anomaly map, heat map

**Anomaly score**:
One number per frame saying how anomalous the frame is.
_Avoid_: image score

**Decider**:
A node that turns scores into decisions with thresholds.
_Avoid_: thresholder, classifier

**Threshold calibration**:
Setting the deciders' thresholds on the validation split to a target: the best F1, a precision or a recall.
_Avoid_: calibration (alone)

**Class model**:
A model of normal data alone that rejects a pixel because it does not resemble normal, without knowing what it
is instead. A classifier trained on known classes is no class model: it assigns an unseen material to one of
them.
_Avoid_: one-class classifier, authentication model

**Component scores**:
The coordinates of a pixel in the few components a reduction such as PCA keeps; chemometrics calls them
scores.
_Avoid_: scores (alone, which are how anomalous a pixel is), projection values

**Score distance**:
How far a pixel's component scores lie from those of normal data: their squared Mahalanobis distance, which
for PCA is Hotelling's T2.
_Avoid_: T2 (outside PCA), leverage

**Orthogonal distance**:
How much of a pixel the components cannot describe: the squared difference between its spectrum and the
spectrum rebuilt from its component scores. For PCA it is called Q.
_Avoid_: Q residual, reconstruction error, SPE

**Combined distance**:
The scores of SIMCA: the score distance and the orthogonal distance, each divided by its mean on normal data,
weighted by its degrees of freedom and added.
_Avoid_: f-value, total distance

**Limit**:
The threshold of a class model, set so that a share alpha of normal pixels lies above it: from a chi-square
fit to the distances of the fit data (chi-square limit), or as the 1 - alpha quantile of normal frames the fit
has not seen (empirical limit). Unlike threshold calibration it needs no foreign pixels.
_Avoid_: critical limit, acceptance limit, cut-off, calibration (alone)

### Annotation

**Object**:
Any physical thing the user annotates. Its kind is its class; one particular one is an instance.

**Class label**:
The name and colour of a class, such as person. COCO calls it a category.
_Avoid_: label (alone), label class

**Class id**:
The integer that stands for a class label in a mask. Class id 0 is the background in the segmentation losses,
`SegMetrics` and `SegmentationAnomalyScore`; the class-map nodes mark pixels without a class with their
`background_value`, -1 by default.
_Avoid_: category id (COCO's word), label id, class index (alone)

**Instance**:
One particular object, such as one person. It is one track within a session, or one marked region that is
not tracked.
_Avoid_: object (for one particular one)

**Instance label**:
The name and id an instance carries, the same on every frame.

**Annotation**:
What the user records about a scene: class labels, instances with their instance labels, and the regions
marked for them.
_Avoid_: labels (as the umbrella)

**Mask**:
A region of pixels, as a model returns it or as a mask prompt draws it.

**Prompt**:
What the user gives the model to say which object is meant: a point, a box, a mask, an exemplar or a text.

**Point prompt**:
A prompt of one point, positive (part of the object) or negative (not part of it).
_Avoid_: click (for the prompt itself)

**Prompted frame**:
The frame on which a track got its prompt.

**Track**:
One instance followed across the frames of one session.
_Avoid_: object id

**Track id**:
The number that names a track; unique within a session and kept in the labels file.

**Propagation**:
Running the model from the prompted frame over later frames to follow the tracks prompted for that run.

**Propagated mask**:
A mask a propagation produced for a track on a frame after the prompted frame.

### gRPC server

**Server**:
The gRPC server a launcher starts.

**Server session**:
A client's workspace on the server.
_Avoid_: session (in this sense)

**Train stream**:
One `Train` call on a server session, from its first progress response to its last, the post-fit steps included.
A server session runs one Train stream at a time.
_Avoid_: training run (for the stream), train call

**Runtime**:
The per-session process the server starts to run a pipeline.
_Avoid_: child, child runtime

**Runtime environment**:
The Python environment the server composes for a runtime from the plugins its pipeline names.
_Avoid_: child env, child environment

**Launcher**:
The program that starts the server and owns its settings (CUVIS.NEXT, a container entrypoint).
_Avoid_: host app

**Client**:
Whoever calls the server's RPCs. CUVIS.NEXT is both launcher and client; a notebook is only a client.

**Token**:
The shared secret the launcher gives the server and its clients.
_Avoid_: API key, password, server token

**Runtime token**:
The secret the server makes for each runtime and sends on its own calls to it.
_Avoid_: child token

**Allowed roots**:
The folders a client path must stay inside. Plain "roots" is fine after first use.
_Avoid_: allowed folders, whitelist, sandbox

**Plugins directory**:
A folder of plugin manifests, one per plugin, that a pipeline's plugin names resolve against: the launcher's,
a command-line run's, or the one that ships with cuvis-ai. When the launcher's is set, the server registers
only the manifests in it.
_Avoid_: plugins folder, catalog

**Health port**:
A port that answers health checks without the token.

**Staged save**:
A save that replaces the target only once the new file is complete.
_Avoid_: atomic write, temp file

**Crash-log store**:
The folder that keeps the logs of runtimes that died.
_Avoid_: crash dump
