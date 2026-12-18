[![DOI](https://joss.theoj.org/papers/10.21105/joss.07484/status.svg)](https://doi.org/10.21105/joss.07484)
[![CMake](https://github.com/Collab4exaNBody/exaDEM/actions/workflows/cmake.yml/badge.svg)](https://github.com/Collab4exaNBody/exaDEM/actions/workflows/cmake.yml)
[![Spack](https://github.com/Collab4exaNBody/exaDEM/actions/workflows/spack.yml/badge.svg)](https://github.com/Collab4exaNBody/exaDEM/actions/workflows/spack.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

# ExaDEM

![](doc/logo/exaDEMlogo2.png)

ExaDEM is a software solution in the field of computational simulations. It's a Discrete Element Method (DEM) code developed within the exaNBody framework. This framework provides the basis for DEM functionalities and performance optimizations. A notable aspect of ExaDEM is its hybrid parallelization approach, which combines the use of MPI (Message Passing Interface) and Threads (OpenMP). This combination aims to enhance computation times for simulations, making them more efficient and manageable.

Additionally, ExaDEM offers compatibility with MPI+GPUs, using the CUDA programming model (Onika layer). This feature provides the option to leverage GPU processing power for potential performance gains in simulations. Written in C++20, ExaDEM is built on a contemporary codebase. It aims to provide researchers and engineers with a tool for adressing DEM simulations.

## Documentation


<img src="https://github.com/user-attachments/assets/a1891669-f579-4dd3-a109-82f2fe3cd587" width="200">

Documentation is available here: 

- Website: [ExaDEM Website](https://collab4exanbody.github.io/doc_exaDEM/)

- Main Sections:
  - [Overview](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/Overview.html#overview-of-exadem)
  - [Installation](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/Installation.html)
  - [ExaNBody](https://collab4exanbody.github.io/doc_exaDEM/project_exaNBody/index.html)
  - [Spheres](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/spheres.html) / [Polyhedra](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/polyhedra.html)
  - [Force field](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/force_field.html)
  - [Driver](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/drivers.html)
  - [I/O](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/IO.html)
  - [PostPro](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/user_guide/post_processings.html)
  - [Examples](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/Test_cases.html)
  - [Tutorials](https://collab4exanbody.github.io/doc_exaDEM/project_exaDEM/Tutorial.html)

[PDF version (37 MB)](https://collab4exanbody.github.io/doc_exaDEM/_static/exadem-1-2-2.pdf), automatically generated from the website — GIFs and similar content don't appear.

## Related tools

- [GrainForge](https://github.com/Collab4exaNBody/GrainForge): a standalone web application to build initial granular configurations (spheres or polyhedra, containers, glued cells) and export them as ready-to-run exaDEM or Rockable input decks.

## Community Guidelines

For more details, see `CONTRIBUTING.md`. Main guidelines are:

- For any bug, please create an issue and add the label “bug”. We welcome all feedback to make exaDEM as robust as possible.
- If you would like to participate and add functionality to `exaDEM`, you can find instructions for coding style, tests and pull request process in `CONTRIBUTING.md`.
- If you have any support-related / collaboration questions, please contact the team at `raphael.prat@cea.fr`. If you are a `CEA` member, please request access to the group : "exaNBody & Co. (exaStamp, exaDEM, exaSPH)", an external access can also be provided. 

## Authors and acknowledgment

### Main developers

- Raphaël Prat (CEA/DES) (raphael.prat@cea.fr)
- Thierry Carrard (CEA/DAM)
- Carlo Elia Doncecchi (CEA/DES)
- Vincent Topin (CEA/DES)
- Lhassan Amarsid (CEA/DES)
- Paul Lafourcade (CEA/DAM)

### Contributors

- Vincent Richefeu (CNRS)

### Citation

To cite `exaDEM`, please use : [![DOI](https://joss.theoj.org/papers/10.21105/joss.07484/status.svg)](https://doi.org/10.21105/joss.07484) 

```
@article{prat2025exadem,
  doi = {10.21105/joss.07484},
  url = {https://doi.org/10.21105/joss.07484},
  title={ExaDEM: a HPC application based on exaNBody targeting scalable DEM simulations with complex particle shapes},
  author={Prat, Rapha{\"e}l and Carrard, Thierry and Amarsid, Lhassan and Richefeu, Vincent and Doncecchi, Carlo and Lafourcade, Paul and Latu, Guillaume and Vanson, Jean-Mathieu},
  journal={Journal of Open Source Software},
  volume={10},
  number={106},
  pages={7484},
  year={2025}
}
```

### Acknowledgment

`ExaDEM` is part of the `PLEIADES` platform which has been developped in collaboration with the French nuclear industry - mainly `CEA`, `EDF`, and `Framatome` - for simulation of fuel1 elements.

## License

See `LICENSE.txt`
