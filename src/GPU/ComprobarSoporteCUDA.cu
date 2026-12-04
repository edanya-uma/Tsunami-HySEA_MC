/*
 * Tsunami-HySEA Monte Carlo Edition
 * Copyright (C) 2010-2026 Universidad de Málaga (EDANYA Research Group), Spain
 * https://www.uma.es/edanya - edanya@uma.es
 *
 * SPDX-FileCopyrightText: 2010-2026 Universidad de Málaga (EDANYA Research Group)
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-EDANYA-Commercial
 *
 * Free for noncommercial use under the PolyForm Noncommercial License 1.0.0.
 * Commercial use requires a license from the Universidad de Málaga.
 * See LICENSE and LICENSING.md in the root of the repository.
 */

#include <stdio.h>

// Función que devuelve 0 si la tarjeta gráfica soporta CUDA, 1 si no hay tarjeta gráfica,
// y 2 si hay pero no soporta CUDA
extern "C" int comprobarSoporteCUDA()
{
    int valor, dev, deviceCount;

    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0)
        valor = 1;
	else {
		for (dev=0; dev < deviceCount; ++dev) {
	        cudaDeviceProp deviceProp;
			cudaGetDeviceProperties(&deviceProp, dev);
			if (deviceProp.major >= 1)
	            break;
	    }
		if (dev == deviceCount)
			valor = 2;
		else
			valor = 0;
	}
	return valor;
}
