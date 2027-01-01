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
| [A balanced random network + units](brunel.md) | When does a network fire irregularly, and when together? | Brunel (2000), in NEST and Brian2 |

The examples run from one neuron to a network, and each can be read alone. The last one gives every quantity its
unit, from the parameters to the figures; the others use plain numbers in Dewdrop's [own units](../guide/units.md).
New users may want to read [Getting started](../guide/getting-started.md) first.

The code on these pages runs each time the documentation is built, apart from a few long runs whose figures are stored;
those pages say so. Each page also tests one of its results against a formula or a theory.
