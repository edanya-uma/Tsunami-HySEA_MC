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

#ifndef _SHAREDMEM_H_
#define _SHAREDMEM_H_

// Access to the dynamically allocated shared memory of a kernel from templated
// code. A dynamically sized "extern __shared__" array cannot be declared with
// a template type directly, so a single untyped buffer is declared and cast
// to the requested type. The size of the buffer is set at kernel launch.
template <class T>
struct SharedMemory
{
	__device__ T* getPointer()
	{
		extern __shared__ __align__(sizeof(double2)) unsigned char sharedmem_raw[];
		return reinterpret_cast<T*>(sharedmem_raw);
	}
};

#endif
