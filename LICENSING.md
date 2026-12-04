# Licensing of Tsunami-HySEA Monte Carlo Edition

Copyright (C) 2010-2026 Universidad de Málaga (EDANYA Research Group), Spain.
All rights not expressly granted are reserved.

`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-EDANYA-Commercial`

Tsunami-HySEA Monte Carlo Edition is developed by the EDANYA Research Group
(Differential Equations, Numerical Analysis and Applications) of the
Universidad de Málaga (UMA), Spain. The Universidad de Málaga holds the
exploitation rights.

Starting with this public release (version 3.8.1), Tsunami-HySEA Monte Carlo
Edition is **dual-licensed**. You may use it under **one** of the following two
licenses.

## 1. Noncommercial use: PolyForm Noncommercial License 1.0.0

The full text is in the [LICENSE](LICENSE) file and at
<https://polyformproject.org/licenses/noncommercial/1.0.0>.

This license is free of charge. It lets you use, study, modify and redistribute
Tsunami-HySEA Monte Carlo Edition for any noncommercial purpose. It expressly
covers use by educational institutions, public research organizations, public
safety organizations, government institutions, charitable organizations and
environmental protection organizations, regardless of their source of funding.

As we understand it, this includes for example:

- universities and public research centres using the software for research
  and teaching;
- national and regional tsunami warning centres, civil protection authorities
  and other public bodies using it for early warning, hazard assessment
  (including probabilistic tsunami hazard analysis) and emergency management;
- individuals using it for personal research or study with no anticipated
  commercial application.

## 2. Commercial use: EDANYA Commercial License

Any use for a commercial purpose requires a separate written license from the
Universidad de Málaga. This includes, for example:

- companies using Tsunami-HySEA Monte Carlo Edition, internally or to deliver
  consultancy, engineering services, hazard or risk studies, insurance or
  reinsurance modelling, or any other paid service;
- incorporating Tsunami-HySEA Monte Carlo Edition, or any work based on it,
  into a product or service that is sold or otherwise offered commercially,
  including software as a service;
- private entities running Tsunami-HySEA Monte Carlo Edition on behalf of a
  public body (for example under a service contract), since their own use is
  commercial.

Commercial licenses are non-exclusive and are agreed case by case through the
Universidad de Málaga's technology transfer office (OTRI). To request one,
contact **edanya@uma.es**. See
[LICENSES/LicenseRef-EDANYA-Commercial.txt](LICENSES/LicenseRef-EDANYA-Commercial.txt).

If you are not sure which license applies to your use, contact us before using
the software. The examples above explain how we understand the licenses. If
there is any conflict, the text of the applicable license prevails.

## Citation

We ask that you cite Tsunami-HySEA Monte Carlo Edition in any publication,
report or operational product obtained with it:

> EDANYA Research Group (2026). Tsunami-HySEA Monte Carlo Edition (version 3.8.1) [software]. Universidad de Málaga. https://github.com/edanya-uma/Tsunami-HySEA_MC

Machine-readable citation metadata is in [CITATION.cff](CITATION.cff). The
README lists the reference papers on the numerical scheme and its validation.

The `Required Notice:` lines at the top of the [LICENSE](LICENSE) file must be
passed on to anyone who receives a copy of any part of the software (see the
*Notices* section of the PolyForm Noncommercial License).

## Names and trademarks

Neither license grants any right to use the names "HySEA", "Tsunami-HySEA",
"EDANYA" or "Universidad de Málaga", or their logos, to endorse or promote
products or services, except for accurate attribution and citation.

## Earlier versions and other editions

Versions of Tsunami-HySEA Monte Carlo Edition released before 3.8.1 were
distributed only under individual license agreements with the EDANYA Research
Group, and those agreements remain in force for the copies they cover. The
dual-licensing model described here applies to version 3.8.1 and later
public releases.

Tsunami-HySEA Monte Carlo Edition is a different code from the core version of
Tsunami-HySEA published at <https://github.com/edanya-uma/Tsunami-HySEA>,
which has its own license. The license of one does not apply to the other.

## Third-party components

Every source file states in its header who wrote it and under which terms it is
distributed. The following files are, or contain, third-party code. They are
**not** covered by the PolyForm Noncommercial License 1.0.0 nor by the EDANYA
Commercial License, and they remain subject to the rights and terms of their
original authors:

| File | Origin | Terms |
| --- | --- | --- |
| `src/GPU/DC3D.cu` | C/CUDA translation of the DC3D subroutine by Y. Okada (Okada, 1992, *Bull. Seismol. Soc. Am.* 82(2), 1018–1040), adapted for GPU by EDANYA | Rights of the original author |
| `src/GPU/prtoxy.cu` | C/CUDA translation of the Fortran subroutine PRTOXY (Gauss–Krüger projection), adapted for GPU by EDANYA | Rights of the original author |
| `src/OkadaTriangular.cxx` (function `PRTOXYC` only) | C++ port of the same PRTOXY subroutine. The rest of the file is EDANYA code under the licenses above | Rights of the original author |
| `src/GPU/Reduccion_kernel.cu` | Reduction kernels adapted from the "reduction" example of the NVIDIA CUDA SDK/samples | NVIDIA license terms |
| `src/cmake/FindNetCDF.cmake` | <https://github.com/jedbrown/cmake-modules> | BSD-2-Clause, see [LICENSES/BSD-2-Clause-cmake-modules.txt](LICENSES/BSD-2-Clause-cmake-modules.txt) |

`src/GPU/sharedmem.cuh` is EDANYA's own minimal implementation and is covered
by the licenses above; it replaces a file of the same name from the NVIDIA CUDA
SDK, which is not distributed with this repository.

External dependencies that are not distributed with Tsunami-HySEA Monte Carlo
Edition (such as CUDA, MPI or NetCDF) must be obtained and used under their own
licenses.

## Contributions

Because Tsunami-HySEA Monte Carlo Edition is dual-licensed, the Universidad de
Málaga needs to hold the necessary rights over all of its code. We can only
accept external contributions (pull requests, patches or ports to other
architectures) from authors who have signed the EDANYA Contributor License
Agreement. That agreement allows the Universidad de Málaga to distribute the
contribution under both licenses above. Please contact edanya@uma.es before
contributing.

## Contact

EDANYA Research Group, Universidad de Málaga
<https://www.uma.es/edanya> · <https://edanya.uma.es/hysea> · edanya@uma.es
