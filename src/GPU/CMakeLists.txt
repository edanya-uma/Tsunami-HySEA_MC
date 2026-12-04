# Tsunami-HySEA Monte Carlo Edition
# Copyright (C) 2010-2026 Universidad de Málaga (EDANYA Research Group), Spain
# https://www.uma.es/edanya - edanya@uma.es
#
# SPDX-FileCopyrightText: 2010-2026 Universidad de Málaga (EDANYA Research Group)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-EDANYA-Commercial
#
# Free for noncommercial use under the PolyForm Noncommercial License 1.0.0.
# Commercial use requires a license from the Universidad de Málaga.
# See LICENSE and LICENSING.md in the root of the repository.

INCLUDE_DIRECTORIES(${CMAKE_SOURCE_DIR})
CUDA_INCLUDE_DIRECTORIES(${CMAKE_SOURCE_DIR} ${MPI_INCLUDE_PATH})

CUDA_ADD_LIBRARY(GPU
			ComprobarSoporteCUDA.cu
			ShallowWater.cu
			Timestep.cu
			AristaCommon.cu
			AristaVer_kernel.cu
			AristaHor_kernel.cu
			Reduccion_kernel.cu
			Volumen_kernel.cu
			NestedMeshesCommon.cu
			NestedMeshesDif.cu
			NestedMeshesVal.cu
			FriccionVariable.cu
			Metrics.cu
			netcdf.cu
			netcdfSeries.cu
			Matriz.cu
			Deformacion.cu
			DC3D.cu
			prtoxy.cu)

TARGET_LINK_LIBRARIES(GPU
			${MPI_LIBRARIES}
			${CUDA_CUFFT_LIBRARIES}
			${NETCDF_LIBRARIES}
			${CMAKE_THREAD_LIBS_INIT})

