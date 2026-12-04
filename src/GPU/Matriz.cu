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

#ifndef _MATRIZ_H_
#define _MATRIZ_H_

#include "Constantes.hxx"

/***********************/
/* Definición de tipos */
/***********************/

// Tipo vector 3x1
typedef struct TVec3 {
	double x, y, z;
} TVec3;

// Tipo vector 2x1
typedef double2 TVec2;

/******************************/
/* Inicialización de vectores */
/******************************/

// Copia el vector in en out
__device__ void v_copy2(TVec2 *in, TVec2 *out) {
	out->x = in->x;
	out->y = in->y;
}

// Copia el vector in en out
__device__ void v_copy3(TVec3 *in, TVec3 *out) {
	out->x = in->x;
	out->y = in->y;
	out->z = in->z;
}

// Pone todos los elementos del vector v a cero
__device__ void v_zero2(TVec2 *v) {
	v->x = 0.0;
	v->y = 0.0;
}

// Pone todos los elementos del vector v a cero
__device__ void v_zero3(TVec3 *v) {
	v->x = 0.0;
	v->y = 0.0;
	v->z = 0.0;
}

#endif
