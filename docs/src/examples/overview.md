```@meta
CurrentModule = Dewdrop
```

# Worked examples

Each page rebuilds a published simulation in Dewdrop, one step at a time, in the order of the original. The opening of
the page links to the original, so you can read the two side by side.

| Example | Question | Original |
|:---|:---|:---|
| [Firing rate against input current](fi-curve.md) | How fast does a neuron fire for a given input? | Brian2 |
| [Synaptic responses](synapses.md) | What does a spike do to its target? | Brian2 and NEST |
| [A neuron driven by noise](noisy-neuron.md) | How do the rate and regularity of firing depend on noise? | *Neuronal Dynamics*, chapter 8 |
| [Firing patterns of the AdEx neuron](firing-patterns.md) | Which firing patterns can one neuron model produce? | Naud et al. (2008), in Brian2 |
| [A balanced random network + units](brunel.md) | When does a network fire irregularly, and when together? | Brunel (2000), in NEST and Brian2 |
| [A cortical microcircuit](microcircuit.md) | Can wiring explain why layers and cell types fire at different rates? | Potjans and Diesmann (2014), in NEST |
| [A traveling pulse](traveling-pulse.md) | How fast does activity spread along a line of neurons? | Golomb and Ermentrout (2000) |
| [Training a small classifier](classifier.md) | How can a network of spiking neurons be trained? | SpyTorch, tutorial 1 |
| [The Ising model](ising.md) | When is a general simulator the right tool, and when a kernel of your own? | Onsager (1944) and Yang (1952), exact solutions |

The examples run from one neuron to large and trained networks, and each can be read alone. The balanced random network
gives every quantity its unit, from the parameters to the figures; the others use plain numbers in Dewdrop's
[own units](../guide/units.md).
New users may want to read [Getting started](../guide/getting-started.md) first.

The code on these pages runs each time the documentation is built, apart from a few long runs whose figures are stored;
those pages say so. Each page also tests one of its results against a formula, a theory, or a separate calculation.
