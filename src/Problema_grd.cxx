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

#ifndef _PROBLEMA_H_
#define _PROBLEMA_H_

#include "Constantes.hxx"
#if (INGV == 1)
#include "OkadaTriangular.cxx"
#endif
#include <sys/stat.h> 
#include <fstream>
#include <sstream>
#include <cstring>
#include <limits.h>
#include <mpi.h>

/********************/
/* Funciones NetCDF */
/********************/

extern void leerTamanoSubmallaGRD(const char *nombre_fich, int nivel, int submalla, int *nvx, int *nvy);
extern void abrirGRD(const char *nombre_fich, int nivel, int submalla, MPI_Comm comm);
extern void leerLongitudGRD(int nivel, int submalla, double *lon);
extern void leerLatitudGRD(int nivel, int submalla, double *lat);
extern void leerBatimetriaGRD(int nivel, int submalla, int inix_cluster, int iniy_cluster, int num_volx, int num_voly, float *bati);
extern void leerEtaGRD(int nivel, int submalla, int inix_cluster, int iniy_cluster, int num_volx, int num_voly, float *eta);
extern void cerrarGRD(int nivel, int submalla);
extern void leerDeformacionGRD(const char *nombre_fich, int *nvx, int *nvy, double *lon, double *lat, float *def);

extern bool existeVariableNetCDF(int nivel, int submalla, const char *nombre_var);
extern double obtenerValorAtributoIntNetCDF(int nivel, int submalla, const char *nombre_var);
extern float obtenerValorAtributoFloatNetCDF(int nivel, int submalla, const char *nombre_var);
extern void obtenerValorAtributoTextNetCDF(int nivel, int submalla, const char *nombre_atr, char *txt);
extern int obtenerNumEstadoNetCDF(int nivel, int submalla, double tiempo);
extern double obtenerUltimoTiempoNetCDF(int nivel, int submalla);
extern void leerBatimetriaNetCDF(int nivel, int submalla, int inix_cluster, int iniy_cluster, int num_volx,
			int num_voly, double *lon, double *lat, float *bati);
extern void leerEtaNetCDF(int nivel, int submalla, int inix_nc, int iniy_nc, int nx_nc, int ny_nc, int num, float *eta);
extern void leerUxNetCDF(int nivel, int submalla, int inix_nc, int iniy_nc, int nx_nc, int ny_nc, int num, float *ux);
extern void leerUyNetCDF(int nivel, int submalla, int inix_nc, int iniy_nc, int nx_nc, int ny_nc, int num, float *uy);

extern void abrirTimeSeriesOldNC(const char *nombre_fich);
extern int obtenerNumPuntosTimeSeriesOldNC();
extern void leerLongitudesYLatitudesTimeSeriesOldNC(double *lonPuntos, double *latPuntos);
extern void cerrarTimeSeriesOldNC();

/**************/
/* Ordenación */
/**************/

void ordenarFallasOkadaStandardPorTiempo(int numFaults, double *LON_C, double *LAT_C, double *DEPTH_C, double *FAULT_L,
		double *FAULT_W, double *STRIKE, double *DIP, double *RAKE, double *SLIP, double *defTime)
{
	int i, j;
	int pos_min;
	double val;

	for (i=0; i<numFaults-1; i++) {
		pos_min = i;
		val = defTime[i];
		for (j=i+1; j<numFaults; j++) {
			if (defTime[j] < defTime[pos_min]) {
				pos_min = j;
				val = defTime[j];
			}
		}
		// Intercambiar elementos i y pos_min
		if (i != pos_min) {
			val = LON_C[i];    LON_C[i] = LON_C[pos_min];      LON_C[pos_min] = val;
			val = LAT_C[i];    LAT_C[i] = LAT_C[pos_min];      LAT_C[pos_min] = val;
			val = DEPTH_C[i];  DEPTH_C[i] = DEPTH_C[pos_min];  DEPTH_C[pos_min] = val;
			val = FAULT_L[i];  FAULT_L[i] = FAULT_L[pos_min];  FAULT_L[pos_min] = val;
			val = FAULT_W[i];  FAULT_W[i] = FAULT_W[pos_min];  FAULT_W[pos_min] = val;
			val = STRIKE[i];   STRIKE[i] = STRIKE[pos_min];    STRIKE[pos_min] = val;
			val = DIP[i];      DIP[i] = DIP[pos_min];          DIP[pos_min] = val;
			val = RAKE[i];     RAKE[i] = RAKE[pos_min];        RAKE[pos_min] = val;
			val = SLIP[i];     SLIP[i] = SLIP[pos_min];        SLIP[pos_min] = val;
			val = defTime[i];  defTime[i] = defTime[pos_min];  defTime[pos_min] = val;
		}
	}
}

#if (INGV == 1)

void ordenarFallasOkadaTriangularPorTiempo(int numFaults, double2 LON_LAT_v[MAX_FAULTS][3], double DEPTH_v[MAX_FAULTS][4],
		double2 vc[MAX_FAULTS][4], double *LONCTRI, double *LATCTRI, double SLIPVEC[MAX_FAULTS][3], double *RAKE,
		double *SLIP, double *defTime)
{
	int i, j;
	int pos_min;
	double val;
	double2 val2;

	for (i=0; i<numFaults-1; i++) {
		pos_min = i;
		val = defTime[i];
		for (j=i+1; j<numFaults; j++) {
			if (defTime[j] < defTime[pos_min]) {
				pos_min = j;
				val = defTime[j];
			}
		}
		// Intercambiar elementos i y pos_min
		val2 = LON_LAT_v[i][0];  LON_LAT_v[i][0] = LON_LAT_v[pos_min][0];  LON_LAT_v[pos_min][0] = val2;
		val2 = LON_LAT_v[i][1];  LON_LAT_v[i][1] = LON_LAT_v[pos_min][1];  LON_LAT_v[pos_min][1] = val2;
		val2 = LON_LAT_v[i][2];  LON_LAT_v[i][2] = LON_LAT_v[pos_min][2];  LON_LAT_v[pos_min][2] = val2;
		val  = DEPTH_v[i][0];    DEPTH_v[i][0] = DEPTH_v[pos_min][0];      DEPTH_v[pos_min][0] = val;
		val  = DEPTH_v[i][1];    DEPTH_v[i][1] = DEPTH_v[pos_min][1];      DEPTH_v[pos_min][1] = val;
		val  = DEPTH_v[i][2];    DEPTH_v[i][2] = DEPTH_v[pos_min][2];      DEPTH_v[pos_min][2] = val;
		val  = DEPTH_v[i][3];    DEPTH_v[i][3] = DEPTH_v[pos_min][3];      DEPTH_v[pos_min][3] = val;
		val2 = vc[i][0];         vc[i][0] = vc[pos_min][0];                vc[pos_min][0] = val2;
		val2 = vc[i][1];         vc[i][1] = vc[pos_min][1];                vc[pos_min][1] = val2;
		val2 = vc[i][2];         vc[i][2] = vc[pos_min][2];                vc[pos_min][2] = val2;
		val2 = vc[i][3];         vc[i][3] = vc[pos_min][3];                vc[pos_min][3] = val2;
		val  = LONCTRI[i];       LONCTRI[i] = LONCTRI[pos_min];            LONCTRI[pos_min] = val;
		val  = LATCTRI[i];       LATCTRI[i] = LATCTRI[pos_min];            LATCTRI[pos_min] = val;
		val  = SLIPVEC[i][0];    SLIPVEC[i][0] = SLIPVEC[pos_min][0];      SLIPVEC[pos_min][0] = val;
		val  = SLIPVEC[i][1];    SLIPVEC[i][1] = SLIPVEC[pos_min][1];      SLIPVEC[pos_min][1] = val;
		val  = SLIPVEC[i][2];    SLIPVEC[i][2] = SLIPVEC[pos_min][2];      SLIPVEC[pos_min][2] = val;
		val  = RAKE[i];          RAKE[i] = RAKE[pos_min];                  RAKE[pos_min] = val;
		val  = SLIP[i];          SLIP[i] = SLIP[pos_min];                  SLIP[pos_min] = val;
		val  = defTime[i];       defTime[i] = defTime[pos_min];            defTime[pos_min] = val;
	}
}

#endif

void ordenarFallasFicherosPorTiempo(int numFaults, double **deformacionNivel0, int4 *submallasDef,
		double *defTime, double *temp, int64_t tam_datos)
{
	int i, j;
	int pos_min;
	double vald;
	int4 vali;

	for (i=0; i<numFaults-1; i++) {
		pos_min = i;
		vald = defTime[i];
		for (j=i+1; j<numFaults; j++) {
			if (defTime[j] < defTime[pos_min]) {
				pos_min = j;
				vald = defTime[j];
			}
		}
		// Intercambiar elementos i y pos_min
		if (i != pos_min) {
			memcpy(temp, deformacionNivel0[i], tam_datos);
			memcpy(deformacionNivel0[i], deformacionNivel0[pos_min], tam_datos);
			memcpy(deformacionNivel0[pos_min], temp, tam_datos);
			vali = submallasDef[i];  submallasDef[i] = submallasDef[pos_min];  submallasDef[pos_min] = vali;
			vald = defTime[i];       defTime[i] = defTime[pos_min];            defTime[pos_min] = vald;
		}
	}
}

// Devuelve true si existe el fichero, false en otro caso
bool existeFichero(string fichero)
{
	struct stat stFichInfo;
	bool existe;
	int intStat;

	// Obtenemos los atributos del fichero
	intStat = stat(fichero.c_str(), &stFichInfo);
	if (intStat == 0) {
		// Hemos obtenido los atributos del fichero. Por tanto, el fichero existe.
		existe = true;
	}
	else {
		// No hemos obtenido los atributos del fichero. Notar que esto puede
		// significar que no tenemos permiso para acceder al fichero. Para
		// hacer esta comprobación, comprobar los valores de intStat.
		existe = false;
	}

	return existe;
}

void liberarMemoria(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 **datosVolumenesNivel_1,
		double2 **datosVolumenesNivel_2, float *batiOriginal[MAX_LEVELS], tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int *numSubmallasNivel, int **posCopiaNivel, bool **refinarNivel, double2 *bufferEnviosMPISupInf_1, double2 *bufferEnviosMPIIzqDer_1,
		double2 *bufferEnviosMPISupInf_2, double2 *bufferEnviosMPIIzqDer_2, double *friccionesNivel0, int2 *posicionesVolumenesGuardado,
		double *lonPuntos, double *latPuntos, int okada_flag, int numFaults, double **deformacionNivel0, double *datosGRD, int id_hebra)
{
	int l, j;

	if (bufferEnviosMPISupInf_1 != NULL)		cudaFreeHost(bufferEnviosMPISupInf_1);
	if (bufferEnviosMPIIzqDer_1 != NULL)		cudaFreeHost(bufferEnviosMPIIzqDer_1);
	if (bufferEnviosMPISupInf_2 != NULL)		cudaFreeHost(bufferEnviosMPISupInf_2);
	if (bufferEnviosMPIIzqDer_2 != NULL)		cudaFreeHost(bufferEnviosMPIIzqDer_2);
	if (friccionesNivel0 != NULL)				free(friccionesNivel0);
	if (posicionesVolumenesGuardado != NULL)	free(posicionesVolumenesGuardado);
	if (lonPuntos != NULL)		free(lonPuntos);
	if (latPuntos != NULL)		free(latPuntos);
	if (datosGRD != NULL)		free(datosGRD);
	if (okada_flag == DEFORMATION_FROM_FILE) {
		for (j=0; j<numFaults; j++)
			if (deformacionNivel0[j] != NULL) free(deformacionNivel0[j]);
	}

	for (l=0; l<numNiveles; l++) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if ((datosClusterCPU[l][j].iniy != -1) || (id_hebra == 0)) {
				if (datosNivel[l][j].areaYCosPhi != NULL)		free(datosNivel[l][j].areaYCosPhi);
				if (datosNivel[l][j].anchoVolumenes != NULL)	free(datosNivel[l][j].anchoVolumenes);
				if (datosNivel[l][j].altoVolumenes != NULL)		free(datosNivel[l][j].altoVolumenes);
				if (datosNivel[l][j].longitud != NULL)			free(datosNivel[l][j].longitud);
				if (datosNivel[l][j].latitud != NULL)			free(datosNivel[l][j].latitud);
			}
		}
		if (batiOriginal[l] != NULL)			free(batiOriginal[l]);
		if (datosVolumenesNivel_1[l] != NULL)	free(datosVolumenesNivel_1[l]);
		if (datosVolumenesNivel_2[l] != NULL)	free(datosVolumenesNivel_2[l]);
		if (l > 0) {
			if (posCopiaNivel[l] != NULL)		free(posCopiaNivel[l]);
		}
		if ((numNiveles > 1) && (l < numNiveles-1)) {
			if (refinarNivel[l] != NULL)		free(refinarNivel[l]);
		}
	}
}

void liberarMemoriaDeformacion(double *longitudDeformacion, double *latitudDeformacion)
{
	if (longitudDeformacion != NULL) free(longitudDeformacion);
	if (latitudDeformacion != NULL) free(latitudDeformacion);
}

/**********************************/
/* Continuación de una simulación */
/**********************************/

// Devuelve:
// 1 si existen los ficheros NetCDF resultado, tienen eta, ux y uy, y todas las variables guardadas y parámetros coinciden (se continúa la simulación)
// 2 si existen los ficheros NetCDF resultado pero alguno no tiene eta, ux o uy
// 3 si existen los ficheros NetCDF resultado pero en alguno las variables guardadas no coinciden
// 4 si existen los ficheros NetCDF resultado pero los parámetros no coinciden
// 5 si algún fichero NetCDF resultado no existe
int continuarSimulacion(int numNiveles, int *numSubmallasNivel, string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL],
		VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL], double CFL, int tipo_friccion,
		string fich_friccion, double mf0, double vmax, double epsilon_h, double hpos, double *cvisNivel,
		double borde_sup, double borde_inf, double borde_izq, double borde_der, int leer_fichero_puntos,
		double L, double H, double Q, MPI_Comm comm)
{
	char cadena[256];
	VariablesGuardado vg;
	bool encontrado;
	double val;
	int l, j;
	int tfric;

	// Comprobamos si existen todos los ficheros NetCDF resultado
	l = 0;
	encontrado = false;
	while ((l < numNiveles) && (! encontrado)) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if (! existeFichero((prefijo[l][j])+".nc"))
				encontrado = true;
		}
		l++;
	}
	if (leer_fichero_puntos == 1) {
		if (! existeFichero((prefijo[0][0])+"_ts.nc"))
			encontrado = true;
	}
	if (encontrado) return 5;

	// En este punto existen todos los ficheros NetCDF resultado
	for (l=0; l<numNiveles; l++) {
		for (j=0; j<numSubmallasNivel[l]; j++)
			abrirGRD(((prefijo[l][j])+".nc").c_str(), l, j, comm);
	}

	// Comprobamos si todos tienen almacenado eta, ux y uy
	l = 0;
	encontrado = false;
	while ((l < numNiveles) && (! encontrado)) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if ((! existeVariableNetCDF(l, j, "eta")) || (! existeVariableNetCDF(l, j, "ux")) || (! existeVariableNetCDF(l, j, "uy")))
				encontrado = true;
		}
		l++;
	}
	if (encontrado) {
		for (l=0; l<numNiveles; l++) {
			for (j=0; j<numSubmallasNivel[l]; j++)
				cerrarGRD(l, j);
		}
		return 2;
	}

	// Comprobamos si las variables guardadas coinciden
	l = 0;
	encontrado = false;
	while ((l < numNiveles) && (! encontrado)) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			vg = guardarVariables[l][j];
			if ((vg.eta == 0) || (vg.velocidades == 0))
				encontrado = true;
			else if ((vg.eta_max == 1) && (! existeVariableNetCDF(l, j, "max_height")))
				encontrado = true;
			else if ((vg.eta_max == 0) && (existeVariableNetCDF(l, j, "max_height")))
				encontrado = true;
			else if ((vg.modulo_velocidades == 1) && (! existeVariableNetCDF(l, j, "u")))
				encontrado = true;
			else if ((vg.modulo_velocidades == 0) && (existeVariableNetCDF(l, j, "u")))
				encontrado = true;
			else if ((vg.modulo_velocidades_max == 1) && (! existeVariableNetCDF(l, j, "max_u")))
				encontrado = true;
			else if ((vg.modulo_velocidades_max == 0) && (existeVariableNetCDF(l, j, "max_u")))
				encontrado = true;
			else if ((vg.modulo_caudales_max == 1) && (! existeVariableNetCDF(l, j, "max_q")))
				encontrado = true;
			else if ((vg.modulo_caudales_max == 0) && (existeVariableNetCDF(l, j, "max_q")))
				encontrado = true;
			else if ((vg.flujo_momento == 1) && (! existeVariableNetCDF(l, j, "mom_flux_x")))
				encontrado = true;
			else if ((vg.flujo_momento == 0) && (existeVariableNetCDF(l, j, "mom_flux_x")))
				encontrado = true;
			else if ((vg.flujo_momento_max == 1) && (! existeVariableNetCDF(l, j, "max_mom_flux")))
				encontrado = true;
			else if ((vg.flujo_momento_max == 0) && (existeVariableNetCDF(l, j, "max_mom_flux")))
				encontrado = true;
			else if ((vg.tiempos_llegada == 1) && (! existeVariableNetCDF(l, j, "arrival_times")))
				encontrado = true;
			else if ((vg.tiempos_llegada == 0) && (existeVariableNetCDF(l, j, "arrival_times")))
				encontrado = true;
		}
		l++;
	}
	if (encontrado) {
		for (l=0; l<numNiveles; l++) {
			for (j=0; j<numSubmallasNivel[l]; j++)
				cerrarGRD(l, j);
		}
		return 3;
	}

	// Comprobamos si los valores de los parámetros coinciden
	vmax = vmax*(Q/H);
	epsilon_h = epsilon_h*H;
	hpos = hpos*H;
	l = 0;
	encontrado = false;
	while ((l < numNiveles) && (! encontrado)) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if (existeVariableNetCDF(l, j, "upper_border")) {
				// El fichero NetCDF almacena las condiciones de borde
				obtenerValorAtributoTextNetCDF(l, j, "upper_border", cadena);
				if (strcmp(cadena, (fabs(borde_sup-1.0) < 1e-6) ? "open" : "wall") != 0)
					encontrado = true;
				obtenerValorAtributoTextNetCDF(l, j, "lower_border", cadena);
				if (strcmp(cadena, (fabs(borde_inf-1.0) < 1e-6) ? "open" : "wall") != 0)
					encontrado = true;
				obtenerValorAtributoTextNetCDF(l, j, "left_border", cadena);
				if (strcmp(cadena, (fabs(borde_izq-1.0) < 1e-6) ? "open" : "wall") != 0)
					encontrado = true;
				obtenerValorAtributoTextNetCDF(l, j, "right_border", cadena);
				if (strcmp(cadena, (fabs(borde_der-1.0) < 1e-6) ? "open" : "wall") != 0)
					encontrado = true;
			}
			val = obtenerValorAtributoFloatNetCDF(l, j, "CFL");
			if (fabs(CFL - val) > 1e-5)
				encontrado = true;
			val = obtenerValorAtributoFloatNetCDF(l, j, "max_speed_water");
			if (fabs(vmax - val) > 1e-4)
				encontrado = true;
			val = obtenerValorAtributoFloatNetCDF(l, j, "epsilon_h");
			if (fabs(epsilon_h - val) > 1e-5)
				encontrado = true;
			val = obtenerValorAtributoFloatNetCDF(l, j, "threshold_2swaf");
			if (fabs(hpos - val) > 1e-2)
				encontrado = true;
			sprintf(cadena, "stability_coefficient_level_%d", l);
			val = obtenerValorAtributoFloatNetCDF(l, j, cadena);
			if (fabs(1.0 - cvisNivel[l] - val) > 1e-5)
				encontrado = true;
			if (! existeVariableNetCDF(l, j, "friction_type")) {
				// Fricción fija en el fichero NetCDF
				if (tipo_friccion == VARIABLE_FRICTION)
					encontrado = true;
				else {
					val = obtenerValorAtributoFloatNetCDF(l, j, "water_bottom_friction");
					if (fabs(mf0 - val) > 1e-5)
						encontrado = true;
				}
			}
			else {
				tfric = obtenerValorAtributoIntNetCDF(l, j, "friction_type");
				if (tfric == FIXED_FRICTION) {
					// Fricción fija en el fichero NetCDF
					if (tipo_friccion == VARIABLE_FRICTION)
						encontrado = true;
					else {
						val = obtenerValorAtributoFloatNetCDF(l, j, "water_bottom_friction");
						if (fabs(mf0 - val) > 1e-5)
							encontrado = true;
					}
				}
				else {
					// Fricción variable en el fichero NetCDF
					if (tipo_friccion == FIXED_FRICTION)
						encontrado = true;
					else {
						obtenerValorAtributoTextNetCDF(l, j, "water_bottom_friction_file", cadena);
						if (strcmp((char *) fich_friccion.c_str(), cadena) != 0)
							encontrado = true;
					}
				}
			}
		}
		l++;
	}
	for (l=0; l<numNiveles; l++) {
		for (j=0; j<numSubmallasNivel[l]; j++)
			cerrarGRD(l, j);
	}
	if (encontrado) {
		return 4;
	}

	return 1;
}

/*******************************/
/* Lectura de datos de fichero */
/*******************************/

template <class T>
void obtenerSiguienteDato(ifstream &fich, T &dato)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> dato;
}

void obtenerDatosFallaOkadaStandard(ifstream &fich, double &time, double &LON_C, double &LAT_C, double &DEPTH_C,
			double &FAULT_L, double &FAULT_W, double &STRIKE, double &DIP, double &RAKE, double &SLIP)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> time >> LON_C >> LAT_C >> DEPTH_C >> FAULT_L >> FAULT_W >> STRIKE >> DIP >> RAKE >> SLIP;
}

void obtenerDatosVentanaComputacion(ifstream &fich, double &lon_centro, double &lat_centro, double &radioComp)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");  
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> lon_centro >> lat_centro >> radioComp;
}

#if (INGV == 1)

void obtenerDatosFallaOkadaTriangular(ifstream &fich, double &time, double &LON_v1, double &LAT_v1, double &DEPTH_v1,
			double &LON_v2, double &LAT_v2, double &DEPTH_v2, double &LON_v3, double &LAT_v3, double &DEPTH_v3,
			double &RAKE, double &SLIP)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");  
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> time >> LON_v1 >> LAT_v1 >> DEPTH_v1 >> LON_v2 >> LAT_v2 >> DEPTH_v2 >> LON_v3 >> LAT_v3 >> DEPTH_v3 >> RAKE >> SLIP;   
}

void obtenerDatosGaussiana(ifstream &fich, double &lon, double &lat, double &height, double &sigma)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> lon >> lat >> height >> sigma;
}

#endif

void obtenerDatosFallaFichero(ifstream &fich, double &time, string &fich_def)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> time >> fich_def;
}

void obtenerDatosGuardadoSubmalla(ifstream &fich, int &eta, int &eta_max, int &velocidades, int &modulo_velocidades,
		int &modulo_velocidades_max, int &modulo_caudales_max, int &flujo_momento, int &flujo_momento_max, int &tiempos_llegada)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> eta >> eta_max >> velocidades >> modulo_velocidades >> modulo_velocidades_max >> modulo_caudales_max >> flujo_momento >> flujo_momento_max >> tiempos_llegada;
}

void obtenerTiemposGuardadoNetCDFNiveles(ifstream &fich, int numNiveles, double *tiempoGuardarNetCDF)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;
	int i;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");  
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	iss >> tiempoGuardarNetCDF[0];
	for (i=1; i<numNiveles; i++) {
		// Si hay menos tiempos que niveles, asignamos el último tiempo al resto de niveles
		if (! (iss >> tiempoGuardarNetCDF[i]))
			tiempoGuardarNetCDF[i] = tiempoGuardarNetCDF[i-1];
	}
}

void obtenerCvisNiveles(ifstream &fich, int numNiveles, double *cvisNivel)
{
	string linea;
	istringstream iss;
	size_t pos;
	bool repetir = true;
	int i;

	while (repetir) {
		getline(fich,linea);
		// Eliminamos blancos al principio de linea
		pos = linea.find_first_not_of(" \t\r\n");  
		if (pos != string::npos) {
			linea.erase(0,pos);
			if (linea[0] != '#')
				repetir = false;
		}
	}
	iss.str(linea);
	for (i=0; i<numNiveles; i++) {
		iss >> cvisNivel[i];
	}
}

template void obtenerSiguienteDato<int>(ifstream &fich, int &dato);
template void obtenerSiguienteDato<double>(ifstream &fich, double &dato);
template void obtenerSiguienteDato<string>(ifstream &fich, string &dato);

/****************/
/* Cargar datos */
/****************/

bool hayErrorEnTiemposGuardarNetCDF(int numNiveles, double *tiempoGuardarNetCDF)
{
	double tiempo_nivel0 = tiempoGuardarNetCDF[0];
	double t, part_dec, part_int;
	bool hay_error = false;
	int l;

	if ((numNiveles > 1) && (tiempo_nivel0 >= 0.0)) {
		for (l=1; l<numNiveles; l++) {
			t = tiempoGuardarNetCDF[l];
			part_dec = modf(tiempo_nivel0/t, &part_int);
			if (fabs(part_dec) > 1e-6)
				hay_error = true;
		}
	}

	return hay_error;
}

// Devuelve la posición correspondiente del punto (x,y) en los vectores de datos
// de las submallas indicadas, -1 si el punto no está en las submallas. Sólo se
// comprueban las submallas que tengan como padre submallaSup
int posicionEnSubmallas(TDatosClusterCPU *datosClusterCPU, int x, int y, int4 *submallas, int numSubmallas,
						int submallaSup, int *submallaNivelSuperior)
{
	int inix, finx, iniy, finy;
	int i, pos;
	bool encontrado;

	pos = i = 0;
	encontrado = false;
	while ((i < numSubmallas) && (! encontrado)) {
		if (datosClusterCPU[i].iniy != -1) {
			if (submallaNivelSuperior[i] == submallaSup) {
				inix = submallas[i].x;
				iniy = submallas[i].y;
				finx = inix + submallas[i].z;
				finy = iniy + submallas[i].w;
				if ((x >= inix) && (x < finx) && (y >= iniy) && (y < finy)) {
					encontrado = true;
					pos += (y-iniy+2-datosClusterCPU[i].iniy)*(datosClusterCPU[i].numVolx+4) + (x-inix+2-datosClusterCPU[i].inix);
				}
				else {
					pos += (datosClusterCPU[i].numVolx + 4)*(datosClusterCPU[i].numVoly + 4);
				}
			}
			else {
				pos += (datosClusterCPU[i].numVolx + 4)*(datosClusterCPU[i].numVoly + 4);
			}
		}
		i++;
	}

	if (! encontrado) pos = -1;

	return pos;
}

int2 obtenerIndicePunto(int num_niveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
		tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double lon, double lat)
{
	int i, j, l, s;
	int pos_ini, inix, iniy;
	int2 pos;
	double *longitud, *latitud;
	int nvx, nvy;
	int nvxTotal, nvyTotal;
	bool encontrado;
	// En submallasNivel[l][s].w está num_voly_total
	// En datosClusterCPU[l][s].numVoly está num_voly del cluster

	pos.x = pos.y = -1;
	encontrado = false;
	l = num_niveles-1;
	while ((l >= 0) && (! encontrado)) {
		s = 0;
		pos_ini = 0;
		while ((s < numSubmallasNivel[l]) && (! encontrado)) {
			if (datosClusterCPU[l][s].iniy != -1) {
				longitud = datosNivel[l][s].longitud;
				latitud = datosNivel[l][s].latitud;
				nvxTotal = submallasNivel[l][s].z;
				nvyTotal = submallasNivel[l][s].w;
				nvx = datosClusterCPU[l][s].numVolx;
				nvy = datosClusterCPU[l][s].numVoly;
				// Buscamos el índice en longitud
				if (lon >= longitud[0]) {
					i = 0;
					while ((i < nvxTotal) && (! encontrado))  {
						if (longitud[i] >= lon) {
							encontrado = true;
							if (fabs(lon - longitud[max(i-1,0)]) < fabs(lon - longitud[i]))
								i = max(i-1,0);
						}
						else i++;
					}
					if (encontrado) {
						// Si la longitud está dentro del dominio, buscamos el índice en latitud
						encontrado = false;
						if (lat >= latitud[0]) {
							j = 0;
							while ((j < nvyTotal) && (! encontrado))  {
								if (latitud[j] >= lat) {
									encontrado = true;
									if (fabs(lat - latitud[max(j-1,0)]) < fabs(lat - latitud[j]))
										j = max(j-1,0);
								}
								else j++;
							}
							inix = datosClusterCPU[l][s].inix;
							iniy = datosClusterCPU[l][s].iniy;
							if (encontrado && (j >= iniy) && (j < iniy+nvy) && (i >= inix) && (i < inix+nvx)) {
									pos.x = l;
									pos.y = pos_ini + (j-iniy+2)*(nvx+4) + (i-inix+2);
							}
						}
					}
				}
				pos_ini += (nvx + 4)*(nvy + 4);
			}
			s++;
		}
		l--;
	}

	return pos;
}

// Se utiliza al obtener las coordenadas del nivel 0 de la esquina superior izquierda de una submalla
// que tiene la deformación de Okada. También se usa al asignar submallasDeformacion, para obtener
// la posición del centro de la ventana de computación
void obtenerIndicePuntoNivel0(tipoDatosSubmalla *datosNivel0, int4 submallaNivel0, double lon,
		double lat, int *inix, int *iniy)
{
	int i, j;
	double *longitud, *latitud;
	int nvx, nvy;
	bool encontrado;

	encontrado = false;
	longitud = datosNivel0->longitud;
	latitud = datosNivel0->latitud;
	nvx = submallaNivel0.z;
	nvy = submallaNivel0.w;
	// Buscamos el índice en longitud
	if (lon >= longitud[0]) {
		i = 0;
		while ((i < nvx) && (! encontrado))  {
			if (longitud[i] >= lon) {
				encontrado = true;
				if (fabs(lon - longitud[max(i-1,0)]) < fabs(lon - longitud[i]))
					i = max(i-1,0);
			}
			else i++;
		}
		if (encontrado) {
			// Si la longitud está dentro del dominio, buscamos el índice en latitud
			encontrado = false;
			if (lat >= latitud[0]) {
				j = 0;
				while ((j < nvy) && (! encontrado))  {
					if (latitud[j] >= lat) {
						encontrado = true;
						if (fabs(lat - latitud[max(j-1,0)]) < fabs(lat - latitud[j]))
							j = max(j-1,0);
					}
					else j++;
				}
			}
		}
		if (encontrado) {
			*inix = i;
			*iniy = j;
		}
	}
}

// Se usa al continuar una simulación guardada para saber si el punto (lon,lat) ya estaba
// en la anterior lista de puntos. Devuelve su posición o -1 si no está
int obtenerPosEnPuntosGuardado(double *lonPuntos, double *latPuntos, int num_puntos, double lon, double lat)
{
	int i;
	bool encontrado = false;

	i = 0;
	while ((i < num_puntos) && (! encontrado)) {
		if ((fabs(lonPuntos[i] - lon) < 1e-6) && (fabs(latPuntos[i] - lat) < 1e-6))
			encontrado = true;
		else i++;
	}

	return (encontrado ? i : -1);
}

void copiarDeformacionEnNivel0(double *deformacionNivel0, float *datosDef, int4 submallaDef, double H)
{
	int i, j, pos;
	int nvx, nvy;

	nvx = submallaDef.z;
	nvy = submallaDef.w;
	for (j=0; j<nvy; j++) {
		for (i=0; i<nvx; i++) {
			pos = j*nvx + i;
			deformacionNivel0[pos] = ((double) datosDef[pos])/H;
		}
	}
}

// Asigna inix, numVolx, iniy, numVoly, numVolumenes, iniLeer y numVolsLeer en datosClusterCPU[nivel][submalla]
void obtenerDatosClusterSubmalla(TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int nivel, int submalla,
			int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int *ratioRefNivel,
			int2 *iniGlobalSubmalla, int *ratioRefAcumNivel)
{
	int i, j;
	int inix_n0, finx_n0, numVolx_n0;
	int inix_sub, finx_sub, numVolx_sub;
	int iniy_n0, finy_n0, numVoly_n0;
	int iniy_sub, finy_sub, numVoly_sub;
	int ratio;

	// PROCESAMIENTO EN LA DIMENSIÓN X
	// Calculamos inix_sub, finx_sub, numVolx_sub, inix_n0, finx_n0 y numVolx_n0 en coordenadas
	// de la resolución de la submalla
	inix_sub = submallasNivel[nivel][submalla].x;
	ratio = ratioRefNivel[nivel];
	j = submallaNivelSuperior[nivel][submalla];
	for (i=nivel-1; i>=0; i--) {
		inix_sub += ratio*submallasNivel[i][j].x;
		ratio *= ratioRefNivel[i];
		j = submallaNivelSuperior[i][j];
	}
	numVolx_sub = submallasNivel[nivel][submalla].z;
	finx_sub = inix_sub + numVolx_sub - 1;

	inix_n0 = ratio*datosClusterCPU[0][0].inix;
	numVolx_n0 = ratio*datosClusterCPU[0][0].numVolx;
	finx_n0 = inix_n0 + numVolx_n0 - 1;

	if ((inix_sub <= finx_n0) && (finx_sub >= inix_n0)) {
		// La submalla está total o parcialmente dentro del subdominio
		if (inix_sub >= inix_n0) {
			// La submalla empieza dentro del subdominio
			datosClusterCPU[nivel][submalla].inix = 0;
			datosClusterCPU[nivel][submalla].iniLeerX = 0;
			if (finx_sub <= finx_n0) {
				datosClusterCPU[nivel][submalla].numVolx = numVolx_sub;
				datosClusterCPU[nivel][submalla].numVolsLeerX = numVolx_sub;
			}
			else {
				datosClusterCPU[nivel][submalla].numVolx = finx_n0 - inix_sub + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerX = finx_n0 - inix_sub + 3;
			}
		}
		else {
			// La submalla empieza antes del subdominio
			datosClusterCPU[nivel][submalla].inix = inix_n0 - inix_sub;
			datosClusterCPU[nivel][submalla].iniLeerX = inix_n0 - inix_sub - 2;
			if (finx_sub <= finx_n0) {
				datosClusterCPU[nivel][submalla].numVolx = finx_sub - inix_n0 + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerX = finx_sub - inix_n0 + 3;
			}
			else {
				datosClusterCPU[nivel][submalla].numVolx = finx_n0 - inix_n0 + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerX = finx_n0 - inix_n0 + 5;
			}
		}
	}
	else {
		// La submalla está fuera del subdominio en la dimensión X
		datosClusterCPU[nivel][submalla].inix = -1;
	}

	// PROCESAMIENTO EN LA DIMENSIÓN Y
	// Calculamos iniy_sub, finy_sub, numVoly_sub, iniy_n0, finy_n0 y numVoly_n0 en coordenadas
	// de la resolución de la submalla
	iniy_sub = submallasNivel[nivel][submalla].y;
	ratio = ratioRefNivel[nivel];
	j = submallaNivelSuperior[nivel][submalla];
	for (i=nivel-1; i>=0; i--) {
		iniy_sub += ratio*submallasNivel[i][j].y;
		ratio *= ratioRefNivel[i];
		j = submallaNivelSuperior[i][j];
	}
	numVoly_sub = submallasNivel[nivel][submalla].w;
	finy_sub = iniy_sub + numVoly_sub - 1;

	iniy_n0 = ratio*datosClusterCPU[0][0].iniy;
	numVoly_n0 = ratio*datosClusterCPU[0][0].numVoly;
	finy_n0 = iniy_n0 + numVoly_n0 - 1;

	if ((iniy_sub <= finy_n0) && (finy_sub >= iniy_n0)) {
		// La submalla está total o parcialmente dentro del subdominio
		if (iniy_sub >= iniy_n0) {
			// La submalla empieza dentro del subdominio
			datosClusterCPU[nivel][submalla].iniy = 0;
			datosClusterCPU[nivel][submalla].iniLeerY = 0;
			if (finy_sub <= finy_n0) {
				datosClusterCPU[nivel][submalla].numVoly = numVoly_sub;
				datosClusterCPU[nivel][submalla].numVolsLeerY = numVoly_sub;
			}
			else {
				datosClusterCPU[nivel][submalla].numVoly = finy_n0 - iniy_sub + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerY = finy_n0 - iniy_sub + 3;
			}
		}
		else {
			// La submalla empieza antes del subdominio
			datosClusterCPU[nivel][submalla].iniy = iniy_n0 - iniy_sub;
			datosClusterCPU[nivel][submalla].iniLeerY = iniy_n0 - iniy_sub - 2;
			if (finy_sub <= finy_n0) {
				datosClusterCPU[nivel][submalla].numVoly = finy_sub - iniy_n0 + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerY = finy_sub - iniy_n0 + 3;
			}
			else {
				datosClusterCPU[nivel][submalla].numVoly = finy_n0 - iniy_n0 + 1;
				datosClusterCPU[nivel][submalla].numVolsLeerY = finy_n0 - iniy_n0 + 5;
			}
		}
		datosClusterCPU[nivel][submalla].numVolumenes = (datosClusterCPU[nivel][submalla].numVolx)*(datosClusterCPU[nivel][submalla].numVoly);
	}
	else {
		// La submalla está fuera del subdominio en la dimensión Y
		datosClusterCPU[nivel][submalla].iniy = -1;
	}

	if ((datosClusterCPU[nivel][submalla].inix == -1) || (datosClusterCPU[nivel][submalla].iniy == -1)) {
		// La submalla está fuera del subdominio en la dimensión X o en la Y, o sea,
		// está totalmente fuera del subdominio
		datosClusterCPU[nivel][submalla].inix = -1;
		datosClusterCPU[nivel][submalla].iniy = -1;
		datosClusterCPU[nivel][submalla].numVolx = -1;
		datosClusterCPU[nivel][submalla].numVoly = -1;
		datosClusterCPU[nivel][submalla].numVolumenes = -1;
		datosClusterCPU[nivel][submalla].iniLeerX = -1;
		datosClusterCPU[nivel][submalla].numVolsLeerX = -1;
		datosClusterCPU[nivel][submalla].iniLeerY = -1;
		datosClusterCPU[nivel][submalla].numVolsLeerY = -1;
	}

	// Asignamos iniGlobalSubmalla y el ratio acumulado
	iniGlobalSubmalla->x = inix_sub;
	iniGlobalSubmalla->y = iniy_sub;
	ratioRefAcumNivel[nivel] = ratio;
}

// Devuelve 0 si todo ha ido bien, 1 si ha habido algún error
#if (INGV == 1)
int cargarDatosProblema(string fich_prob, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], string &nombre_bati,
		string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numNiveles, int *okada_flag, int *kajiura_flag, double *depth_kajiura, string &fich_okada,
		int *numFaults, double *LON_C, double *LAT_C, double *DEPTH_C, double *FAULT_L, double *FAULT_W, double *STRIKE, double *DIP, double *RAKE,
		double *SLIP, double *defTime, double2 LON_LAT_v[MAX_FAULTS][3], double DEPTH_v[MAX_FAULTS][4], double2 vc[MAX_FAULTS][4], double *LONCTRI,
		double *LATCTRI, double SLIPVEC[MAX_FAULTS][3], double **deformacionNivel0, string *fich_def, double *lonGauss, double *latGauss,
		double *heightGauss, double *sigmaGauss, float *batiOriginal[MAX_LEVELS], double2 **datosVolumenesNivel_1, double2 **datosVolumenesNivel_2,
		double **datosGRD, tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int4 *submallasDeformacion,
		int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int64_t *numVolumenesNivel, int posSubmallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int **posCopiaNivel, bool **refinarNivel, int *leer_fichero_puntos, double2 **bufferEnviosMPISupInf_1, double2 **bufferEnviosMPIIzqDer_1,
		double2 **bufferEnviosMPISupInf_2, double2 **bufferEnviosMPIIzqDer_2, int2 **posicionesVolumenesGuardado, int *numPuntosGuardarAnt,
		int *numPuntosGuardarTotal, double **lonPuntos, double **latPuntos, int *numVolxTotalNivel0, int *numVolyTotalNivel0, double *Hmin_global,
		double *borde_sup, double *borde_inf, double *borde_izq, double *borde_der, int *tam_spongeSup, int *tam_spongeInf, int *tam_spongeIzq,
		int *tam_spongeDer, double *tiempo_tot, double *tiempoGuardarNetCDF, VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double *tiempoGuardarSeries, double *CFL, int *tipo_friccion, string &fich_friccion, double **friccionesNivel0, double *vmax,
		double *epsilon_h, double *hpos, double *cvisNivel, int *continuar_simulacion, double *tiempo_continuar, int *numEstadoNetCDF,
		int *ratioRefNivel, int *ratioRefAcumNivel, bool *haySubmallasAdyacentesNivel, double *L, double *H, double *Q, double *T,
		int num_procs, int *num_procsX, int *num_procsY, MPI_Comm *comm_cartesiano, int id_hebra_orig, int id_hebra, string &fich_ent)
#else
int cargarDatosProblema(string fich_prob, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], string &nombre_bati,
		string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numNiveles, int *okada_flag, int *kajiura_flag, double *depth_kajiura, string &fich_okada,
		int *numFaults, double *LON_C, double *LAT_C, double *DEPTH_C, double *FAULT_L, double *FAULT_W, double *STRIKE, double *DIP, double *RAKE,
		double *SLIP, double *defTime, double **deformacionNivel0, string *fich_def, float *batiOriginal[MAX_LEVELS], double2 **datosVolumenesNivel_1,
		double2 **datosVolumenesNivel_2, double **datosGRD, tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int4 *submallasDeformacion, int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int64_t *numVolumenesNivel,
		int posSubmallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int **posCopiaNivel, bool **refinarNivel, int *leer_fichero_puntos,
		double2 **bufferEnviosMPISupInf_1, double2 **bufferEnviosMPIIzqDer_1, double2 **bufferEnviosMPISupInf_2, double2 **bufferEnviosMPIIzqDer_2,
		int2 **posicionesVolumenesGuardado, int *numPuntosGuardarAnt, int *numPuntosGuardarTotal, double **lonPuntos, double **latPuntos,
		int *numVolxTotalNivel0, int *numVolyTotalNivel0, double *Hmin_global, double *borde_sup, double *borde_inf, double *borde_izq,
		double *borde_der, int *tam_spongeSup, int *tam_spongeInf, int *tam_spongeIzq, int *tam_spongeDer, double *tiempo_tot,
		double *tiempoGuardarNetCDF, VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL], double *tiempoGuardarSeries, double *CFL,
		int *tipo_friccion, string &fich_friccion, double **friccionesNivel0, double *vmax, double *epsilon_h, double *hpos, double *cvisNivel,
		int *continuar_simulacion, double *tiempo_continuar, int *numEstadoNetCDF, int *ratioRefNivel, int *ratioRefAcumNivel,
		bool *haySubmallasAdyacentesNivel, double *L, double *H, double *Q, double *T, int num_procs, int *num_procsX, int *num_procsY,
		MPI_Comm *comm_cartesiano, int id_hebra_orig, int id_hebra, string &fich_ent)
#endif
{
	int i, j, k, l, m;
	int pos, pos_ini;
	int2 posPunto;
	int nvx, nvy;
	int nvxTotal, nvyTotal;
	int inix, iniy;
	int ratio;
	int ini_leerx, num_vols_leerx;
	int ini_leery, num_vols_leery;
	int numVolumenesTotalNivel0;
	int sizei = sizeof(int);
	int sized = sizeof(double);
	tipoDatosSubmalla *tds;
	double val, val2[3];
	double delta_lon, delta_lat;
	double radio_tierra = EARTH_RADIUS;
	double grad2rad = M_PI/180.0;
	double Hmin, mf0;
	// Stream para leer los ficheros de fricciones, puntos y fallas de Okada
	ifstream fich_fric, fich_ptos, fich_fallas;
	// Directorio donde se encuentran los ficheros de datos
	string directorio;
	string fich_topo[MAX_LEVELS][MAX_GRIDS_LEVEL];
	string fich_est[MAX_LEVELS][MAX_GRIDS_LEVEL];
	string fich_puntos, fich_lb;
	char nombre_fich[256];
	double lon, lat;
	bool restar_fila;
	// datosGRD se usará para almacenar tanto el contenido de los ficheros GRD (float)
	// como el contenido de una simulación guardada (double). datosGRDFloat es datosGRD
	// pero leyendo el vector como floats
	float *datosGRD_float;
	int64_t tam_datosGRD;
	int64_t tam_datosMPI, tamf, tamc;
	double *longitudDeformacion = NULL;
	double *latitudDeformacion = NULL;
	bool hayQueCrearAlgunFicheroNetCDF = false;
	// Variables para la ventana de computación de Okada
	int usar_ventana;
	double lon_centro, lat_centro, radioComp;
	double incx, incy;
	int centrox, centroy;
	int radiox, radioy;
	// Variables para MPI
	MPI_Comm comunicadores[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int id_hebra_cart;
	int id_hebraX, id_hebraY;
	int coord_proc[2];
	int dims[2];
	int periods[2];

	// Ponemos en directorio el directorio donde están los ficheros de datos
	i = fich_prob.find_last_of("/");
	if (i > -1) {
		// Directorios indicados con '/' (S.O. distinto de windows)
		directorio = fich_prob.substr(0,i)+"/";
	}
	else {
		i = fich_prob.find_last_of("\\");
		if (i > -1) {
			// Directorios indicados con '\' (S.O. Windows)
			directorio = fich_prob.substr(0,i)+"\\";
		}
		else {
			// No se ha especificado ningún directorio para los ficheros de datos
			directorio = "";
		}
	}

	// Obtenemos el nombre de fich_ent leyendo la línea correspondiente de fich_prob
	ifstream fichprob_stream(fich_prob.c_str());
	for (i=0; i<=id_hebra_orig; i++)
		obtenerSiguienteDato<string>(fichprob_stream, fich_ent);
	fichprob_stream.close();

	// Leemos los datos del problema del fichero de entrada
	*kajiura_flag = 0;
	*depth_kajiura = 0.0;
	*numFaults = 0;
	usar_ventana = 0;
	ifstream fich((directorio+fich_ent).c_str());
	obtenerSiguienteDato<string>(fich, nombre_bati);
	obtenerSiguienteDato<string>(fich, fich_topo[0][0]);
	obtenerSiguienteDato<int>(fich, *okada_flag);
#if (INGV == 1)
	if ((*okada_flag != SEA_SURFACE_FROM_FILE) && (*okada_flag != OKADA_STANDARD) && (*okada_flag != OKADA_STANDARD_FROM_FILE) &&
		(*okada_flag != OKADA_TRIANGULAR) && (*okada_flag != OKADA_TRIANGULAR_FROM_FILE) && (*okada_flag != DEFORMATION_FROM_FILE) && (*okada_flag != GAUSSIAN))
	{
		cerr << "Error in process " << id_hebra_orig << ": The initialization flag should be " << SEA_SURFACE_FROM_FILE << ", " << OKADA_STANDARD << ", ";
		cerr << OKADA_STANDARD_FROM_FILE << ", " << OKADA_TRIANGULAR << ", " << OKADA_TRIANGULAR_FROM_FILE << ", " << DEFORMATION_FROM_FILE << " or " << GAUSSIAN << endl;
		fich.close();
		return 1;
	}
	if (*okada_flag == SEA_SURFACE_FROM_FILE) {
		// Leer el estado inicial de fichero
		obtenerSiguienteDato<string>(fich, fich_est[0][0]);
	}
	else if (*okada_flag == OKADA_STANDARD) {
		// Aplicar Okada estándar
		obtenerSiguienteDato<int>(fich, *kajiura_flag);
		if (*kajiura_flag == 1)
			obtenerSiguienteDato<double>(fich, *depth_kajiura);
		obtenerSiguienteDato<int>(fich, *numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<(*numFaults); i++) {
			obtenerDatosFallaOkadaStandard(fich, defTime[i], LON_C[i], LAT_C[i], DEPTH_C[i], FAULT_L[i],
				FAULT_W[i], STRIKE[i], DIP[i], RAKE[i], SLIP[i]);
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == OKADA_STANDARD_FROM_FILE) {
		// Aplicar Okada estándar leyendo de fichero
		obtenerSiguienteDato<int>(fich, *kajiura_flag);
		if (*kajiura_flag == 1)
			obtenerSiguienteDato<double>(fich, *depth_kajiura);
		obtenerSiguienteDato<string>(fich, fich_okada);
		if (! existeFichero(directorio+fich_okada)) {
			cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_okada << "' not found" << endl;
			fich.close();
			return 1;
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == OKADA_TRIANGULAR) {
		// Aplicar Okada triangular
		obtenerSiguienteDato<int>(fich, *kajiura_flag);
		if (*kajiura_flag == 1)
			obtenerSiguienteDato<double>(fich, *depth_kajiura);
		obtenerSiguienteDato<int>(fich, *numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<(*numFaults); i++) {
			obtenerDatosFallaOkadaTriangular(fich, defTime[i], LON_LAT_v[i][0].x, LON_LAT_v[i][0].y, DEPTH_v[i][0], LON_LAT_v[i][1].x,
				LON_LAT_v[i][1].y, DEPTH_v[i][1], LON_LAT_v[i][2].x, LON_LAT_v[i][2].y, DEPTH_v[i][2], RAKE[i], SLIP[i]);
			if ((DEPTH_v[i][0] < 0.0) || (DEPTH_v[i][1] < 0.0) || (DEPTH_v[i][2] < 0.0)) {
				cerr << "Error in process " << id_hebra_orig << ": The Okada depths should be greater or equal to 0" << endl;
				fich.close();
				return 1;
			}
			obtenerDatosOkadaTriangular(LON_LAT_v[i], RAKE[i], SLIP[i], vc[i], DEPTH_v[i], LATCTRI+i, LONCTRI+i, SLIPVEC[i]);
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == OKADA_TRIANGULAR_FROM_FILE) {
		// Aplicar Okada triangular leyendo de fichero
		obtenerSiguienteDato<int>(fich, *kajiura_flag);
		if (*kajiura_flag == 1)
			obtenerSiguienteDato<double>(fich, *depth_kajiura);
		obtenerSiguienteDato<string>(fich, fich_okada);
		if (! existeFichero(directorio+fich_okada)) {
			cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_okada << "' not found" << endl;
			fich.close();
			return 1;
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == DEFORMATION_FROM_FILE) {
		// Leer las deformaciones de Okada de fichero
		obtenerSiguienteDato<int>(fich, *kajiura_flag);
		if (*kajiura_flag == 1)
			obtenerSiguienteDato<double>(fich, *depth_kajiura);
		obtenerSiguienteDato<int>(fich, *numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<(*numFaults); i++) {
			obtenerDatosFallaFichero(fich, defTime[i], fich_def[i]);
			if (! existeFichero(directorio+fich_def[i])) {
				cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_def[i] << "' not found" << endl;
				fich.close();
				return 1;
			}
		}
	}
	else if (*okada_flag == GAUSSIAN) {
		// Construir gaussiana
		obtenerDatosGaussiana(fich, *lonGauss, *latGauss, *heightGauss, *sigmaGauss);
	}
#else
	if ((*okada_flag != SEA_SURFACE_FROM_FILE) && (*okada_flag != OKADA_STANDARD) && (*okada_flag != OKADA_STANDARD_FROM_FILE) &&
		(*okada_flag != DEFORMATION_FROM_FILE)) {
		cerr << "Error in process " << id_hebra_orig << ": The initialization flag should be " << SEA_SURFACE_FROM_FILE << ", " << OKADA_STANDARD << ", ";
		cerr << OKADA_STANDARD_FROM_FILE << " or " << DEFORMATION_FROM_FILE << endl;
		fich.close();
		return 1;
	}
	if (*okada_flag == SEA_SURFACE_FROM_FILE) {
		// Leer el estado inicial de fichero
		obtenerSiguienteDato<string>(fich, fich_est[0][0]);
	}
	else if (*okada_flag == OKADA_STANDARD) {
		// Aplicar Okada estándar
		obtenerSiguienteDato<int>(fich, *numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<(*numFaults); i++) {
			obtenerDatosFallaOkadaStandard(fich, defTime[i], LON_C[i], LAT_C[i], DEPTH_C[i], FAULT_L[i],
				FAULT_W[i], STRIKE[i], DIP[i], RAKE[i], SLIP[i]);
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == OKADA_STANDARD_FROM_FILE) {
		// Aplicar Okada estándar leyendo de fichero
		obtenerSiguienteDato<string>(fich, fich_okada);
		if (! existeFichero(directorio+fich_okada)) {
			cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_okada << "' not found" << endl;
			fich.close();
			return 1;
		}
		obtenerSiguienteDato<int>(fich, usar_ventana);
		if (usar_ventana == 1) {
			obtenerDatosVentanaComputacion(fich, lon_centro, lat_centro, radioComp);
		}
	}
	else if (*okada_flag == DEFORMATION_FROM_FILE) {
		// Leer las deformaciones de Okada de fichero
		obtenerSiguienteDato<int>(fich, *numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<(*numFaults); i++) {
			obtenerDatosFallaFichero(fich, defTime[i], fich_def[i]);
			if (! existeFichero(directorio+fich_def[i])) {
				cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_def[i] << "' not found" << endl;
				fich.close();
				return 1;
			}
		}
	}
#endif
	obtenerSiguienteDato<string>(fich, prefijo[0][0]);
	obtenerDatosGuardadoSubmalla(fich, guardarVariables[0][0].eta, guardarVariables[0][0].eta_max, guardarVariables[0][0].velocidades,
		guardarVariables[0][0].modulo_velocidades, guardarVariables[0][0].modulo_velocidades_max, guardarVariables[0][0].modulo_caudales_max,
		guardarVariables[0][0].flujo_momento, guardarVariables[0][0].flujo_momento_max, guardarVariables[0][0].tiempos_llegada);
	if (! existeFichero(directorio+fich_topo[0][0])) {
		cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_topo[0][0] << "' not found" << endl;
		fich.close();
		return 1;
	}
	if (*okada_flag == SEA_SURFACE_FROM_FILE) {
		if (! existeFichero(directorio+fich_est[0][0])) {
			cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_est[0][0] << "' not found" << endl;
			fich.close();
			return 1;
		}
	}
	leerTamanoSubmallaGRD((directorio+fich_topo[0][0]).c_str(), 0, 0, numVolxTotalNivel0, numVolyTotalNivel0);
	datosClusterCPU[0][0].numVoly = *numVolyTotalNivel0;
	// Los datos topográficos se leerán después

	if ((*numVolxTotalNivel0 < 2) || (*numVolyTotalNivel0 < 2)) {
		cerr << "Error in process " << id_hebra_orig << ": Mesh size too small. The number of rows and columns should be >= 2" << endl;
		fich.close();
		return 1;
	}

	numSubmallasNivel[0] = 1;
	ratioRefNivel[0] = 1;
	*tiempoGuardarSeries = -1.0;
	obtenerSiguienteDato<int>(fich, *numNiveles);
	if (*numNiveles > MAX_LEVELS) {
		cerr << "Error in process " << id_hebra_orig << ": The maximum number of levels is " << MAX_LEVELS << endl;
		fich.close();
		return 1;
	}
	for (l=1; l<(*numNiveles); l++) {
		obtenerSiguienteDato<int>(fich, ratioRefNivel[l]);
		if ((NUM_HEBRAS_ANCHO_EST < 16) || (NUM_HEBRAS_ALTO_EST < 16)) {
			if ((ratioRefNivel[l] != 2) && (ratioRefNivel[l] != 4) && (ratioRefNivel[l] != 8)) {
				cerr << "Error in process " << id_hebra_orig << ": The refinement ratio should be 2, 4 or 8" << endl;
				fich.close();
				return 1;
			}
		}
		else {
			if ((ratioRefNivel[l] != 2) && (ratioRefNivel[l] != 4) && (ratioRefNivel[l] != 8) && (ratioRefNivel[l] != 16)) {
				cerr << "Error in process " << id_hebra_orig << ": The refinement ratio should be 2, 4, 8 or 16" << endl;
				fich.close();
				return 1;
			}
		}
		// Leemos el tamaño de las submallas
		obtenerSiguienteDato<int>(fich, numSubmallasNivel[l]);
		if (numSubmallasNivel[l] > MAX_GRIDS_LEVEL) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of grids per level is " << MAX_GRIDS_LEVEL << endl;
			fich.close();
			return 1;
		}
		for (i=0; i<numSubmallasNivel[l]; i++) {
			obtenerSiguienteDato<string>(fich, fich_topo[l][i]);
			if (*okada_flag == SEA_SURFACE_FROM_FILE) {
				obtenerSiguienteDato<string>(fich, fich_est[l][i]);
				if (! existeFichero(directorio+fich_est[l][i])) {
					cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_est[l][i] << "' not found" << endl;
					fich.close();
					return 1;
				}
			}
			if (! existeFichero(directorio+fich_topo[l][i])) {
				cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_topo[l][i] << "' not found" << endl;
				fich.close();
				return 1;
			}
			obtenerSiguienteDato<string>(fich, prefijo[l][i]);
			obtenerDatosGuardadoSubmalla(fich, guardarVariables[l][i].eta, guardarVariables[l][i].eta_max, guardarVariables[l][i].velocidades,
				guardarVariables[l][i].modulo_velocidades, guardarVariables[l][i].modulo_velocidades_max, guardarVariables[l][i].modulo_caudales_max,
				guardarVariables[l][i].flujo_momento, guardarVariables[l][i].flujo_momento_max, guardarVariables[l][i].tiempos_llegada);
			leerTamanoSubmallaGRD((directorio+fich_topo[l][i]).c_str(), l, i, &(submallasNivel[l][i].z), &(submallasNivel[l][i].w));
		}
	}
	obtenerSiguienteDato<double>(fich, *borde_sup);
	obtenerSiguienteDato<double>(fich, *borde_inf);
	obtenerSiguienteDato<double>(fich, *borde_izq);
	obtenerSiguienteDato<double>(fich, *borde_der);
	if (((fabs(*borde_sup-1.0) > EPSILON) && (fabs(*borde_sup+1.0) > EPSILON)) ||
		((fabs(*borde_inf-1.0) > EPSILON) && (fabs(*borde_inf+1.0) > EPSILON)) ||
		((fabs(*borde_izq-1.0) > EPSILON) && (fabs(*borde_izq+1.0) > EPSILON)) ||
		((fabs(*borde_der-1.0) > EPSILON) && (fabs(*borde_der+1.0) > EPSILON))) {
		cerr << "Error in process " << id_hebra_orig << ": The border conditions should be 1 or -1" << endl;
		fich.close();
		return 1;
	}
	obtenerSiguienteDato<double>(fich, *tiempo_tot);
	obtenerTiemposGuardadoNetCDFNiveles(fich, *numNiveles, tiempoGuardarNetCDF);
	if (hayErrorEnTiemposGuardarNetCDF(*numNiveles, tiempoGuardarNetCDF)) {
		cerr << "Error in process " << id_hebra_orig << ": The NetCDF saving time of level 0 should be multiple of the NetCDF saving times of the other levels" << endl;
		fich.close();
		return 1;
	}
	obtenerSiguienteDato<int>(fich, *leer_fichero_puntos);
	if (*leer_fichero_puntos == 1) {
		obtenerSiguienteDato<string>(fich, fich_puntos);
		obtenerSiguienteDato<double>(fich, *tiempoGuardarSeries);
		if (! existeFichero(directorio+fich_puntos)) {
			cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_puntos << "' not found" << endl;
			fich.close();
			return 1;
		}
	}
	obtenerSiguienteDato<double>(fich, *CFL);
	obtenerSiguienteDato<double>(fich, *epsilon_h);
	obtenerSiguienteDato<double>(fich, *hpos);
	obtenerCvisNiveles(fich, *numNiveles, cvisNivel);
	obtenerSiguienteDato<int>(fich, *tipo_friccion);
	if (*tipo_friccion == FIXED_FRICTION) {
		obtenerSiguienteDato<double>(fich, mf0);
	}
	else if (*tipo_friccion == VARIABLE_FRICTION) {
		cerr << "Error in process " << id_hebra_orig << ": Variable friction not supported" << endl;
		fich.close();
		return 1;
	}
	else {
		cerr << "Error in process " << id_hebra_orig << ": The friction type flag should be " << FIXED_FRICTION << endl;
		fich.close();
		return 1;
	}
	obtenerSiguienteDato<double>(fich, *vmax);
	obtenerSiguienteDato<double>(fich, *L);
	obtenerSiguienteDato<double>(fich, *H);
	*Q = sqrt(9.81*pow((*H),3.0));
	*T = (*L)*(*H)/(*Q);
	*tiempo_tot /= *T;
	*tiempoGuardarSeries /= *T;
	*vmax /= (*Q)/(*H);
	*epsilon_h /= *H;
	*hpos /= *H;
	radio_tierra /= *L;
	*depth_kajiura /= *H;
	for (l=0; l<(*numNiveles); l++) {
		if (tiempoGuardarNetCDF[l] >= 0.0)
			hayQueCrearAlgunFicheroNetCDF = true;
		tiempoGuardarNetCDF[l] /= *T;
		cvisNivel[l] = 1.0 - cvisNivel[l];
		numEstadoNetCDF[l] = 0;
	}
	fich.close();

	// Tamaños del sponge layer en los cuatro bordes de la malla
	*tam_spongeIzq = ((fabs(*borde_izq-1.0) < EPSILON) ? SPONGE_SIZE : 0);
	*tam_spongeDer = ((fabs(*borde_der-1.0) < EPSILON) ? SPONGE_SIZE : 0);
	*tam_spongeSup = ((fabs(*borde_sup-1.0) < EPSILON) ? SPONGE_SIZE : 0);
	*tam_spongeInf = ((fabs(*borde_inf-1.0) < EPSILON) ? SPONGE_SIZE : 0);

	// Leemos las fallas de Okada si se cargan de fichero
	if ((*okada_flag == OKADA_STANDARD_FROM_FILE) || (*okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
		fich_fallas.open((directorio+fich_okada).c_str());
		fich_fallas >> (*numFaults);
		if (*numFaults > MAX_FAULTS) {
			cerr << "Error in process " << id_hebra_orig << ": The maximum number of faults is " << MAX_FAULTS << endl;
			fich_fallas.close();
			return 1;
		}
		if (*okada_flag == OKADA_STANDARD_FROM_FILE) {
			for (i=0; i<(*numFaults); i++) {
				obtenerDatosFallaOkadaStandard(fich_fallas, defTime[i], LON_C[i], LAT_C[i], DEPTH_C[i], FAULT_L[i],
					FAULT_W[i], STRIKE[i], DIP[i], RAKE[i], SLIP[i]);
			}
		}
		else if (*okada_flag == OKADA_TRIANGULAR_FROM_FILE) {
			for (i=0; i<(*numFaults); i++) {
				obtenerDatosFallaOkadaTriangular(fich_fallas, defTime[i], LON_LAT_v[i][0].x, LON_LAT_v[i][0].y, DEPTH_v[i][0], LON_LAT_v[i][1].x,
					LON_LAT_v[i][1].y, DEPTH_v[i][1], LON_LAT_v[i][2].x, LON_LAT_v[i][2].y, DEPTH_v[i][2], RAKE[i], SLIP[i]);
				if ((DEPTH_v[i][0] < 0.0) || (DEPTH_v[i][1] < 0.0) || (DEPTH_v[i][2] < 0.0)) {
					cerr << "Error in process " << id_hebra_orig << ": The Okada depths should be greater or equal to 0" << endl;
					fich_fallas.close();
					return 1;
				}
				obtenerDatosOkadaTriangular(LON_LAT_v[i], RAKE[i], SLIP[i], vc[i], DEPTH_v[i], LATCTRI+i, LONCTRI+i, SLIPVEC[i]);
			}
		}
		fich_fallas.close();
	}

	// Si tiempoGuardarNetCDF < 0 para todos los niveles, ponemos que no se guarde ninguna variable
	if (! hayQueCrearAlgunFicheroNetCDF) {
		for (l=0; l<(*numNiveles); l++) {
			for (i=0; i<numSubmallasNivel[l]; i++) {
				guardarVariables[l][i].eta = 0;
				guardarVariables[l][i].eta_max = 0;
				guardarVariables[l][i].velocidades = 0;
				guardarVariables[l][i].modulo_velocidades = 0;
				guardarVariables[l][i].modulo_velocidades_max = 0;
				guardarVariables[l][i].modulo_caudales_max = 0;
				guardarVariables[l][i].flujo_momento = 0;
				guardarVariables[l][i].flujo_momento_max = 0;
				guardarVariables[l][i].tiempos_llegada = 0;
			}
		}
	}

	// Leemos el fichero de equilibrado de carga y asignamos los datos leídos
	if ((*numNiveles == 1) && (num_procs == 1))
		sprintf(nombre_fich, "%s_lb_01level_01proc.bin", nombre_bati.c_str());
	else if ((*numNiveles > 1) && (num_procs == 1))
		sprintf(nombre_fich, "%s_lb_%02dlevels_01proc.bin", nombre_bati.c_str(), *numNiveles);
	else if ((*numNiveles == 1) && (num_procs > 1))
		sprintf(nombre_fich, "%s_lb_01level_%02dprocs.bin", nombre_bati.c_str(), num_procs);
	else
		sprintf(nombre_fich, "%s_lb_%02dlevels_%02dprocs.bin", nombre_bati.c_str(), *numNiveles, num_procs);
	fich_lb = string(nombre_fich);
	if (! existeFichero(directorio+fich_lb)) {
		cerr << "Error in process " << id_hebra_orig << ": File '" << directorio+fich_lb << "' not found" << endl;
		return 1;
	}
	fich.open((directorio+fich_lb).c_str(), ios::in | ios::binary);
	// Número de niveles
	fich.read((char *)&k, sizei);
	if (*numNiveles != k) {
		cerr << "Error in process " << id_hebra_orig << ": The number of levels in file '" << directorio+fich_lb;
		cerr << "' do not match (" << k << " != " << (*numNiveles) << ")" << endl;
		fich.close();
		return 1;
	}
	for (l=0; l<(*numNiveles); l++) {
		// haySubmallasAdyacentesNivel
		fich.read((char *)&k, sizei);
		haySubmallasAdyacentesNivel[l] = ((k == 1) ? true : false);
		// Número de submallas
		fich.read((char *)&pos, sizei);
		if (numSubmallasNivel[l] != pos) {
			cerr << "Error in process " << id_hebra_orig << ": The number of submeshes of level " << l << " in file '" << directorio+fich_lb;
			cerr << "' do not match (" << pos << " != " << numSubmallasNivel[l] << ")" << endl;
			fich.close();
			return 1;
		}
		for (j=0; j<pos; j++) {
			// Inicio x
			fich.read((char *)&k, sizei);
			submallasNivel[l][j].x = k;
			// Inicio y
			fich.read((char *)&k, sizei);
			submallasNivel[l][j].y = k;
			// Submalla superior
			fich.read((char *)&k, sizei);
			submallaNivelSuperior[l][j] = k;
		}
	}
	// Número de procesos en X e Y
	fich.read((char *)&k, sizei);
	*num_procsX = k;
	fich.read((char *)&k, sizei);
	*num_procsY = k;
	k = (*num_procsX)*(*num_procsY);
	if (num_procs != k) {
		cerr << "Error in process " << id_hebra_orig << ": The number of processes in file '" << directorio+fich_lb;
		cerr << "' do not match (" << k << " != " << num_procs << ")" << endl;
		fich.close();
		return 1;
	}
	// Creamos el comunicador cartesiano y obtenemos el nuevo id_hebra_cart
	dims[0] = *num_procsX;
	dims[1] = *num_procsY;
	periods[0] = periods[1] = 0;
	MPI_Barrier(MPI_COMM_WORLD);
	MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, comm_cartesiano);
//	MPI_Comm_rank(*comm_cartesiano, &id_hebra_cart);
//	MPI_Cart_coords(*comm_cartesiano, id_hebra_cart, 2, coord_proc);
coord_proc[0] = coord_proc[1] = 0;
	id_hebraX = coord_proc[0];
	id_hebraY = coord_proc[1];

	// Inicio x
	for (i=0; i<id_hebraX; i++) {  // Saltamos el inicio_x de los procesos anteriores a id_hebraX
		fich.read((char *)&k, sizei);
	}
	fich.read((char *)&k, sizei);  // Inicio_x del proceso id_hebra_cart
	datosClusterCPU[0][0].inix = k;
	if (id_hebraX == (*num_procsX)-1) {
		datosClusterCPU[0][0].numVolx = (*numVolxTotalNivel0) - datosClusterCPU[0][0].inix;
	}
	else {
		fich.read((char *)&k, sizei);  // Inicio_x del siguiente proceso en la dimensión X
		datosClusterCPU[0][0].numVolx = k - datosClusterCPU[0][0].inix;
	}
	for (i=id_hebraX+2; i<(*num_procsX); i++) {  // Saltamos el inicio_x del resto de procesos
		fich.read((char *)&k, sizei);
	}

	// Inicio y
	for (i=0; i<id_hebraY; i++) {  // Saltamos el inicio_y de los procesos anteriores a id_hebraY
		fich.read((char *)&k, sizei);
	}
	fich.read((char *)&k, sizei);  // Inicio_y del proceso id_hebra_cart
	datosClusterCPU[0][0].iniy = k;
	if (id_hebraY == (*num_procsY)-1) {
		datosClusterCPU[0][0].numVoly = (*numVolyTotalNivel0) - datosClusterCPU[0][0].iniy;
	}
	else {
		fich.read((char *)&k, sizei);  // Inicio_y del siguiente proceso en la dimensión Y
		datosClusterCPU[0][0].numVoly = k - datosClusterCPU[0][0].iniy;
	}
	datosClusterCPU[0][0].numVolumenes = (datosClusterCPU[0][0].numVolx) * (datosClusterCPU[0][0].numVoly);
	fich.close();

	// Inicio sin equilibrado
/*	datosClusterCPU[0][0].numVolx = (int) ceil((*numVolxTotalNivel0)/(*num_procsX));
	if (datosClusterCPU[0][0].numVolx % 2 != 0) {
		(datosClusterCPU[0][0].numVolx)++;
	}
	int numVolxOtrosNivel0 = datosClusterCPU[0][0].numVolx;
	if (id_hebraX == (*num_procsX)-1) {
		datosClusterCPU[0][0].numVolx = (*numVolxTotalNivel0) - ((*num_procsX)-1)*numVolxOtrosNivel0;
	}
	datosClusterCPU[0][0].inix = id_hebraX*numVolxOtrosNivel0;

	datosClusterCPU[0][0].numVoly = (int) ceil((*numVolyTotalNivel0)/(*num_procsY));
	if (datosClusterCPU[0][0].numVoly % 2 != 0) {
		(datosClusterCPU[0][0].numVoly)++;
	}
	int numVolyOtrosNivel0 = datosClusterCPU[0][0].numVoly;
	if (id_hebraY == (*num_procsY)-1) {
		datosClusterCPU[0][0].numVoly = (*numVolyTotalNivel0) - ((*num_procsY)-1)*numVolyOtrosNivel0;
	}
	datosClusterCPU[0][0].iniy = id_hebraY*numVolyOtrosNivel0;
	datosClusterCPU[0][0].numVolumenes = (datosClusterCPU[0][0].numVolx) * (datosClusterCPU[0][0].numVoly);*/
	// Fin sin equilibrado

	if (datosClusterCPU[0][0].numVolx < 2) {
		cerr << "Error in process " << id_hebra_orig << ": Submesh size too small. Please use less processes in the X dimension" << endl;
		return 1;
	}
	if (datosClusterCPU[0][0].numVoly < 2) {
		cerr << "Error in process " << id_hebra_orig << ": Submesh size too small. Please use less processes in the Y dimension" << endl;
		return 1;
	}

/*	*continuar_simulacion = continuarSimulacion(*numNiveles, numSubmallasNivel, prefijo, guardarVariables, *CFL,
							*tipo_friccion, fich_friccion, mf0, *vmax, *epsilon_h, *hpos, cvisNivel, *borde_sup,
							*borde_inf, *borde_izq, *borde_der, *leer_fichero_puntos, *L, *H, *Q, *comm_cartesiano);*/
*continuar_simulacion = 5;

	// Obtenemos inix, iniy, numVolx, numVoly, numVolumenes, iniLeer y numVolsLeer de todas las submallas.
	// También inicializamos iniGlobalSubmallasNivel y ratioRefAcumNivel
	iniGlobalSubmallasNivel[0][0].x = 0;
	iniGlobalSubmallasNivel[0][0].y = 0;
	ratioRefAcumNivel[0] = 1;
	for (l=1; l<(*numNiveles); l++) {
		for (i=0; i<numSubmallasNivel[l]; i++)
			obtenerDatosClusterSubmalla(datosClusterCPU, submallasNivel, l, i, submallaNivelSuperior, ratioRefNivel,
				&(iniGlobalSubmallasNivel[l][i]), ratioRefAcumNivel);
	}

	// Obtenemos posSubmallaNivelSuperior
	posSubmallaNivelSuperior[0][0] = -1;
	for (l=1; l<(*numNiveles); l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				pos = k = 0;
				while (k < submallaNivelSuperior[l][i]) {
					if (datosClusterCPU[l-1][k].iniy != -1) {
						nvx = datosClusterCPU[l-1][k].numVolx;
						nvy = datosClusterCPU[l-1][k].numVoly;
						pos += (nvx+4)*(nvy+4);
					}
					k++;
				}
				posSubmallaNivelSuperior[l][i] = pos;
			}
			else {
				posSubmallaNivelSuperior[l][i] = -1;
			}
		}
	}

	// Obtenemos numVolumenesNivel
	numVolumenesNivel[0] = (datosClusterCPU[0][0].numVolx+4)*(datosClusterCPU[0][0].numVoly+4);
	for (l=1; l<(*numNiveles); l++) {
		numVolumenesNivel[l] = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				numVolumenesNivel[l] += (nvx+4)*(nvy+4);
			}
		}
	}

	// Leemos el número de puntos de guardado (actual y de la simulación anterior, si existe). Es necesario
	// para la reserva de memoria de datosGRD, ya que los datos de los puntos a guardar se copian
	// en este vector en ShallowWater.cu
	// El resto de los ficheros de puntos se leerá después.
	m = 0;
	*numPuntosGuardarAnt = 0;
	if (*leer_fichero_puntos == 1) {
		fich_ptos.open((directorio+fich_puntos).c_str());
		fich_ptos >> m;
		fich_ptos.close();

		if (*continuar_simulacion == 1) {
			abrirTimeSeriesOldNC(((prefijo[0][0])+"_ts.nc").c_str());
			*numPuntosGuardarAnt = obtenerNumPuntosTimeSeriesOldNC();
		}
	}

	// Reservamos memoria
	cudaSetDevice(id_hebra_orig%GPUS_PER_NODE);
	nvxTotal = *numVolxTotalNivel0;
	nvyTotal = *numVolyTotalNivel0;
	submallasNivel[0][0].z = nvxTotal;
	submallasNivel[0][0].w = nvyTotal;
	numVolumenesTotalNivel0 = nvxTotal*nvyTotal;
	tam_datosGRD = ((int64_t) numVolumenesTotalNivel0)*sizeof(float);  // (Si se lee la deformación inicial de fichero GRD)
	tam_datosMPI = 0;
	for (l=0; l<(*numNiveles); l++) {
		tam_datosGRD = max(tam_datosGRD, numVolumenesNivel[l]*((int64_t) sizeof(double)));  // (Si se continúa una simulación)
		tamf = tamc = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			tds = &(datosNivel[l][i]);
			nvxTotal = submallasNivel[l][i].z;
			nvyTotal = submallasNivel[l][i].w;
			tds->areaYCosPhi = (double2 *) malloc(nvyTotal*sizeof(double2));
			tds->anchoVolumenes = (double *) malloc((nvyTotal+1)*sizeof(double));
			tds->altoVolumenes  = (double *) malloc(nvyTotal*sizeof(double));
			tds->longitud = (double *) malloc(nvxTotal*sizeof(double));
			tds->latitud  = (double *) malloc(nvyTotal*sizeof(double));
			tam_datosGRD = max(tam_datosGRD, nvxTotal*nvyTotal*((int64_t) sizeof(float)));  // (Si se lee una submalla de fichero GRD)
			if (datosClusterCPU[l][i].iniy != -1) {
				// El 8 significa: 2 filas de volComOtroClusterInf + 2 filas de volComClusterSup +
				// 2 filas de volComClusterInf + 2 filas de volComOtroClusterSup (lo mismo para columnas)
				tamf += (datosClusterCPU[l][i].numVolx+4)*8*sizeof(double2);
				tamc += datosClusterCPU[l][i].numVoly*8*sizeof(double2);
			}
		}
		tam_datosMPI = max(tam_datosMPI, max(tamf,tamc));
	}
	k = (*numPuntosGuardarAnt) + m;
	tam_datosGRD = max(tam_datosGRD, 2*k*((int64_t) sizeof(double2)));
	*datosGRD = (double *) malloc(tam_datosGRD);
	datosGRD_float = (float *) (*datosGRD);
	longitudDeformacion = (double *) malloc((*numVolxTotalNivel0)*sizeof(double));
	latitudDeformacion = (double *) malloc((*numVolyTotalNivel0)*sizeof(double));
	cudaMallocHost((void **) bufferEnviosMPISupInf_1, tam_datosMPI);
	cudaMallocHost((void **) bufferEnviosMPIIzqDer_1, tam_datosMPI);
	cudaMallocHost((void **) bufferEnviosMPISupInf_2, tam_datosMPI);
	cudaMallocHost((void **) bufferEnviosMPIIzqDer_2, tam_datosMPI);
	*friccionesNivel0 = (double *) malloc(numVolumenesNivel[0]*sizeof(double));
	if (*okada_flag == DEFORMATION_FROM_FILE) {
		for (i=0; i<(*numFaults); i++)
			deformacionNivel0[i] = (double *) malloc(numVolumenesTotalNivel0*sizeof(double));
	}
	for (l=0; l<(*numNiveles); l++) {
		if (l > 0)
			posCopiaNivel[l] = (int *) malloc(numVolumenesNivel[l]*sizeof(int));
		if (((*numNiveles) > 1) && (l < (*numNiveles)-1))
			refinarNivel[l] = (bool *) malloc(numVolumenesNivel[l]*sizeof(bool));
		batiOriginal[l] = (float *) malloc(numVolumenesNivel[l]*sizeof(float));
		datosVolumenesNivel_1[l] = (double2 *) malloc(numVolumenesNivel[l]*sizeof(double2));
		datosVolumenesNivel_2[l] = (double2 *) malloc(numVolumenesNivel[l]*sizeof(double2));
	}
	if (datosVolumenesNivel_2[(*numNiveles)-1] == NULL) {
		cerr << "Error in process " << id_hebra_orig << ": Not enough CPU memory" << endl;
		liberarMemoria(*numNiveles, datosClusterCPU, datosVolumenesNivel_1, datosVolumenesNivel_2, batiOriginal,
			datosNivel, numSubmallasNivel, posCopiaNivel, refinarNivel, *bufferEnviosMPISupInf_1, *bufferEnviosMPIIzqDer_1,
			*bufferEnviosMPISupInf_2, *bufferEnviosMPIIzqDer_2, *friccionesNivel0, *posicionesVolumenesGuardado,
			*lonPuntos, *latPuntos, *okada_flag, *numFaults, deformacionNivel0, *datosGRD, id_hebra_orig);
		liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);
		return 1;
	}

	// Asignamos los punteros CPU del cluster
	for (l=0; l<(*numNiveles); l++) {
		inix = iniy = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				// j = número de volúmenes en una fila contando los volúmenes fantasma
				j = nvx + 4;
				datosClusterCPU[l][i].datosVolumenesComClusterIzq_1 = (*bufferEnviosMPIIzqDer_1) + iniy + 2;
				datosClusterCPU[l][i].datosVolumenesComClusterIzq_2 = (*bufferEnviosMPIIzqDer_2) + iniy + 2;
				datosClusterCPU[l][i].datosVolumenesComClusterDer_1 = (*bufferEnviosMPIIzqDer_1) + iniy + 4;
				datosClusterCPU[l][i].datosVolumenesComClusterDer_2 = (*bufferEnviosMPIIzqDer_2) + iniy + 4;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterIzq_1 = (*bufferEnviosMPIIzqDer_1) + iniy + 6;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterIzq_2 = (*bufferEnviosMPIIzqDer_2) + iniy + 6;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterDer_1 = (*bufferEnviosMPIIzqDer_1) + iniy;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterDer_2 = (*bufferEnviosMPIIzqDer_2) + iniy;

				datosClusterCPU[l][i].datosVolumenesComClusterSup_1 = (*bufferEnviosMPISupInf_1) + inix + 2*j;
				datosClusterCPU[l][i].datosVolumenesComClusterSup_2 = (*bufferEnviosMPISupInf_2) + inix + 2*j;
				datosClusterCPU[l][i].datosVolumenesComClusterInf_1 = (*bufferEnviosMPISupInf_1) + inix + 4*j;
				datosClusterCPU[l][i].datosVolumenesComClusterInf_2 = (*bufferEnviosMPISupInf_2) + inix + 4*j;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterSup_1 = (*bufferEnviosMPISupInf_1) + inix + 6*j;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterSup_2 = (*bufferEnviosMPISupInf_2) + inix + 6*j;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterInf_1 = (*bufferEnviosMPISupInf_1) + inix;
				datosClusterCPU[l][i].datosVolumenesComOtroClusterInf_2 = (*bufferEnviosMPISupInf_2) + inix;
				inix += (nvx + 4)*8;
				iniy += 8*nvy;
			}
		}
	}

	// Ponemos en iniLeerX e iniLeerY el índice inicial de los volúmenes que hay que leer en los ficheros de datos
	// (considerando los volúmenes de comunicación de los clusters adyacentes, que también se almacenan).
	// Ponemos en numVolsLeerX y numVolsLeerY el número de volúmenes que hay que leer en los ficheros de datos.
	// Dimensión X
	if (id_hebraX == 0) {
		datosClusterCPU[0][0].iniLeerX = 0;
	}
	else {
		datosClusterCPU[0][0].iniLeerX = datosClusterCPU[0][0].inix - 2;
	}
	if (id_hebraX == 0) {
		// Es la primera hebra en X
		if (*num_procsX == 1)
			datosClusterCPU[0][0].numVolsLeerX = datosClusterCPU[0][0].numVolx;
		else
			datosClusterCPU[0][0].numVolsLeerX = datosClusterCPU[0][0].numVolx + 2;
	}
	else if (id_hebraX == (*num_procsX)-1) {
		// Es la última hebra en X
		datosClusterCPU[0][0].numVolsLeerX = datosClusterCPU[0][0].numVolx + 2;
	}
	else {
		// Es una hebra intermedia en X
		datosClusterCPU[0][0].numVolsLeerX = datosClusterCPU[0][0].numVolx + 4;
	}
	// Dimensión Y
	if (id_hebraY == 0) {
		datosClusterCPU[0][0].iniLeerY = 0;
	}
	else {
		datosClusterCPU[0][0].iniLeerY = datosClusterCPU[0][0].iniy - 2;
	}
	if (id_hebraY == 0) {
		// Es la primera hebra en Y
		if (*num_procsY == 1)
			datosClusterCPU[0][0].numVolsLeerY = datosClusterCPU[0][0].numVoly;
		else
			datosClusterCPU[0][0].numVolsLeerY = datosClusterCPU[0][0].numVoly + 2;
	}
	else if (id_hebraY == (*num_procsY)-1) {
		// Es la última hebra en Y
		datosClusterCPU[0][0].numVolsLeerY = datosClusterCPU[0][0].numVoly + 2;
	}
	else {
		// Es una hebra intermedia en Y
		datosClusterCPU[0][0].numVolsLeerY = datosClusterCPU[0][0].numVoly + 4;
	}

	// Creamos los comunicadores de las submallas
	comunicadores[0][0] = *comm_cartesiano;
/*	for (l=1; l<(*numNiveles); l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			k = ((datosClusterCPU[l][i].iniy != -1) ? 1 : 0);
			MPI_Comm_split(*comm_cartesiano, k, id_hebra_cart, &(comunicadores[l][i]));
		}
	}*/

	// Cargamos fricciones
	nvx = datosClusterCPU[0][0].numVolx;
	nvy = datosClusterCPU[0][0].numVoly;
	if (*tipo_friccion == FIXED_FRICTION) {
		// Fricción fija
		for (j=0; j<nvy+4; j++) {
			pos_ini = j*(nvx+4);
			for (i=0; i<nvx+4; i++) {
				pos = pos_ini + i;
				(*friccionesNivel0)[pos] = mf0;
			}
		}
	}

	Hmin = 1e30;
	if (*continuar_simulacion == 1) {
		// Continuación de una simulación anterior
		// Cargamos longitudes, latitudes y topografía del fichero NetCDF resultado
		for (l=0; l<(*numNiveles); l++) {
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				ini_leerx = datosClusterCPU[l][i].iniLeerX;
				ini_leery = datosClusterCPU[l][i].iniLeerY;
				num_vols_leerx = datosClusterCPU[l][i].numVolsLeerX;
				num_vols_leery = datosClusterCPU[l][i].numVolsLeerY;
				abrirGRD(((prefijo[l][i])+".nc").c_str(), l, i, comunicadores[l][i]);
				if ((l == 0) && (i == 0)) {
					*tiempo_continuar = obtenerUltimoTiempoNetCDF(l, i);
					*tiempo_continuar /= (*T);
				}
				numEstadoNetCDF[l] = obtenerNumEstadoNetCDF(l, i, (*tiempo_continuar)*(*T));
				leerBatimetriaNetCDF(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery,
					datosNivel[l][i].longitud, datosNivel[l][i].latitud, datosGRD_float);
				cerrarGRD(l, i);
				if (datosClusterCPU[l][i].iniy != -1) {
					// Copiamos los datos en datosVolumenesNivel
					inix = ((datosClusterCPU[l][i].inix == 0) ? 2 : 0);
					iniy = ((datosClusterCPU[l][i].iniy == 0) ? 2 : 0);
					for (j=0; j<num_vols_leery; j++) {
						pos = pos_ini + (iniy+j)*(nvx+4);
						for (k=0; k<num_vols_leerx; k++) {
							val = (double) (datosGRD_float[j*num_vols_leerx + k]);
							val /= *H;
							datosVolumenesNivel_1[l][pos + inix+k].y = val;
							if (val < Hmin)
								Hmin = val;
						}
					}
					pos_ini += (nvx + 4)*(nvy + 4);
				}
			}
		}
	}
	else {
		// Nueva simulación
		// Leemos longitudes y latitudes y topografía
		nvxTotal = submallasNivel[0][0].z;
		nvyTotal = submallasNivel[0][0].w;
		nvx = datosClusterCPU[0][0].numVolx;
		abrirGRD((directorio+fich_topo[0][0]).c_str(), 0, 0, comunicadores[0][0]);
		leerLongitudGRD(0, 0, *datosGRD);
		for (k=0; k<nvxTotal; k++)
			datosNivel[0][0].longitud[k] = (*datosGRD)[k];
		leerLatitudGRD(0, 0, *datosGRD);
		for (k=0; k<nvyTotal; k++)
			datosNivel[0][0].latitud[k] = (*datosGRD)[k];
		ini_leerx = datosClusterCPU[0][0].iniLeerX;
		ini_leery = datosClusterCPU[0][0].iniLeerY;
		num_vols_leerx = datosClusterCPU[0][0].numVolsLeerX;
		num_vols_leery = datosClusterCPU[0][0].numVolsLeerY;
		leerBatimetriaGRD(0, 0, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, datosGRD_float);
		cerrarGRD(0, 0);
		// inix, iniy: coordenadas x, y de datosVolumenesNivel[0] (empezando por la primera) a partir de la cual se guardan los datos
		inix = ((id_hebraX == 0) ? 2 : 0);
		iniy = ((id_hebraY == 0) ? 2 : 0);
		for (j=0; j<num_vols_leery; j++) {
			for (k=0; k<num_vols_leerx; k++) {
				pos = iniy*(nvx+4) + inix+k;
				val = -1.0*datosGRD_float[j*num_vols_leerx + k];
				val /= *H;
				datosVolumenesNivel_1[0][pos].y = val;
				// Si hay que aplicar Okada o gaussiana inicializamos el estado del volumen con agua plana
				// (el Okada o la gaussiana se aplicarán después en ShallowWater.cu). Si no, el estado
				// se inicializará después al leer el fichero
				datosVolumenesNivel_1[0][pos].x = ((val > 0.0) ? val : 0.0);
				datosVolumenesNivel_2[0][pos].x = 0.0;
				datosVolumenesNivel_2[0][pos].y = 0.0;

				if (val < Hmin)
					Hmin = val;
			}
			iniy++;
		}
		for (l=1; l<(*numNiveles); l++) {
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				nvxTotal = submallasNivel[l][i].z;
				nvyTotal = submallasNivel[l][i].w;
				nvx = datosClusterCPU[l][i].numVolx;
				// Las longitudes y latitudes siempre se leen (también para la hebra 0 para mostrar después los datos correctamente)
				// Leemos longitudes
				abrirGRD((directorio+fich_topo[l][i]).c_str(), l, i, comunicadores[l][i]);
				leerLongitudGRD(l, i, *datosGRD);
				for (k=0; k<nvxTotal; k++)
					datosNivel[l][i].longitud[k] = (*datosGRD)[k];
				// Leemos latitudes
				leerLatitudGRD(l, i, *datosGRD);
				for (k=0; k<nvyTotal; k++)
					datosNivel[l][i].latitud[k] = (*datosGRD)[k];
				// Leemos topografía
				if (datosClusterCPU[l][i].iniy != -1) {
					ini_leerx = datosClusterCPU[l][i].iniLeerX;
					ini_leery = datosClusterCPU[l][i].iniLeerY;
					num_vols_leerx = datosClusterCPU[l][i].numVolsLeerX;
					num_vols_leery = datosClusterCPU[l][i].numVolsLeerY;
					leerBatimetriaGRD(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, datosGRD_float);
					// inix, iniy: coordenadas x, y de datosVolumenesNivel[l] (empezando por la primera)
					// a partir de la cual se guardan los datos
					inix = ((ini_leerx == 0) ? 2 : 0);
					iniy = ((ini_leery == 0) ? 2 : 0);
					for (j=0; j<num_vols_leery; j++) {
						for (k=0; k<num_vols_leerx; k++) {
							pos = pos_ini + iniy*(nvx+4) + inix+k;
							val = -1.0*datosGRD_float[j*num_vols_leerx + k];
							val /= *H;
							datosVolumenesNivel_1[l][pos].y = val;
							// Si hay que aplicar Okada o gaussiana inicializamos el estado del volumen con agua plana
							// (el Okada o la gaussiana se aplicarán después en ShallowWater.cu). Si no, el estado
							// se inicializará después l leer el fichero
							datosVolumenesNivel_1[l][pos].x = ((val > 0.0) ? val : 0.0);
							datosVolumenesNivel_2[l][pos].x = 0.0;
							datosVolumenesNivel_2[l][pos].y = 0.0;

							if (val < Hmin)
								Hmin = val;
						}
						iniy++;
					}
					pos_ini += (nvx + 4)*(datosClusterCPU[l][i].numVoly + 4);
				}
				cerrarGRD(l, i);
			}
		}
	}

	// Obtenemos el mí­nimo Hmin de todos los clusters por reducción
//	MPI_Allreduce (&Hmin, Hmin_global, 1, MPI_DOUBLE, MPI_MIN, *comm_cartesiano);

	// Almacenamos la batimetría original
	for (l=0; l<(*numNiveles); l++) {
		pos_ini = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				for (j=0; j<nvy; j++) {
					for (k=0; k<nvx; k++) {
						pos = pos_ini + (j+2)*(nvx+4) + (k+2);
						batiOriginal[l][pos_ini + j*nvx+k] = (float) ((datosVolumenesNivel_1[l][pos].y)*(*H));
					}
				}
				pos_ini += (nvx + 4)*(nvy + 4);
			}
		}
	}

	// Leemos las deformaciones de Okada si están en fichero, y las ordenamos por el tiempo en el que se producen
	nvxTotal = submallasNivel[0][0].z;
	nvyTotal = submallasNivel[0][0].w;
	if ((*okada_flag == OKADA_STANDARD) || (*okada_flag == OKADA_STANDARD_FROM_FILE)) {
		if (usar_ventana == 0) {
			// La deformación se aplica a todo el dominio
			for (i=0; i<(*numFaults); i++) {
				submallasDeformacion[i].x = 0;
				submallasDeformacion[i].y = 0;
				submallasDeformacion[i].z = nvxTotal;
				submallasDeformacion[i].w = nvyTotal;
			}
		}
		else {
			// La deformación se aplica a la ventana de computación de Okada
			// Convertimos el radio de computación: km->grados->volúmenes
			radioComp = 180.0*radioComp/(M_PI*EARTH_RADIUS*1e-3);
			incx = (datosNivel[0][0].longitud[nvxTotal-1] - datosNivel[0][0].longitud[0])/nvxTotal;
			incy = (datosNivel[0][0].latitud[nvyTotal-1] - datosNivel[0][0].latitud[0])/nvyTotal;
			radiox = (int) round(radioComp/incx);
			radioy = (int) round(radioComp/incy);

			obtenerIndicePuntoNivel0(&(datosNivel[0][0]), submallasNivel[0][0], lon_centro, lat_centro, &centrox, &centroy);
			if ((centrox < 0) || (centroy < 0)) {
				cerr << "Error in process " << id_hebra_orig << ": The center of the Okada computation window is outside of the spatial domain" << endl;
				liberarMemoria(*numNiveles, datosClusterCPU, datosVolumenesNivel_1, datosVolumenesNivel_2, batiOriginal,
					datosNivel, numSubmallasNivel, posCopiaNivel, refinarNivel, *bufferEnviosMPISupInf_1, *bufferEnviosMPIIzqDer_1,
					*bufferEnviosMPISupInf_2, *bufferEnviosMPIIzqDer_2, *friccionesNivel0, *posicionesVolumenesGuardado,
					*lonPuntos, *latPuntos, *okada_flag, *numFaults, deformacionNivel0, *datosGRD, id_hebra_orig);
				liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);
				return 1;
			}

			for (i=0; i<(*numFaults); i++) {
				submallasDeformacion[i].x = max(0, centrox-radiox);
				submallasDeformacion[i].y = max(0, centroy-radioy);
				submallasDeformacion[i].z = min(nvxTotal-1, centrox+radiox) - submallasDeformacion[i].x + 1;
				submallasDeformacion[i].w = min(nvyTotal-1, centroy+radioy) - submallasDeformacion[i].y + 1;
			}
		}
		ordenarFallasOkadaStandardPorTiempo(*numFaults, LON_C, LAT_C, DEPTH_C, FAULT_L, FAULT_W, STRIKE, DIP, RAKE, SLIP, defTime);
	}
#if (INGV == 1)
	else if ((*okada_flag == OKADA_TRIANGULAR) || (*okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
		if (usar_ventana == 0) {
			// La deformación se aplica a todo el dominio
			for (i=0; i<(*numFaults); i++) {
				submallasDeformacion[i].x = 0;
				submallasDeformacion[i].y = 0;
				submallasDeformacion[i].z = nvxTotal;
				submallasDeformacion[i].w = nvyTotal;
			}
		}
		else {
			// La deformación se aplica a la ventana de computación de Okada
			// Convertimos el radio de computación: km->grados->volúmenes
			radioComp = 180.0*radioComp/(M_PI*EARTH_RADIUS*1e-3);
			incx = (datosNivel[0][0].longitud[nvxTotal-1] - datosNivel[0][0].longitud[0])/nvxTotal;
			incy = (datosNivel[0][0].latitud[nvyTotal-1] - datosNivel[0][0].latitud[0])/nvyTotal;
			radiox = (int) round(radioComp/incx);
			radioy = (int) round(radioComp/incy);

			obtenerIndicePuntoNivel0(&(datosNivel[0][0]), submallasNivel[0][0], lon_centro, lat_centro, &centrox, &centroy);
			if ((centrox < 0) || (centroy < 0)) {
				cerr << "Error in process " << id_hebra_orig << ": The center of the Okada computation window is outside of the spatial domain" << endl;
				liberarMemoria(*numNiveles, datosClusterCPU, datosVolumenesNivel_1, datosVolumenesNivel_2, batiOriginal,
					datosNivel, numSubmallasNivel, posCopiaNivel, refinarNivel, *bufferEnviosMPISupInf_1, *bufferEnviosMPIIzqDer_1,
					*bufferEnviosMPISupInf_2, *bufferEnviosMPIIzqDer_2, *friccionesNivel0, *posicionesVolumenesGuardado,
					*lonPuntos, *latPuntos, *okada_flag, *numFaults, deformacionNivel0, *datosGRD, id_hebra_orig);
				liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);
				return 1;
			}

			for (i=0; i<(*numFaults); i++) {
				submallasDeformacion[i].x = max(0, centrox-radiox);
				submallasDeformacion[i].y = max(0, centroy-radioy);
				submallasDeformacion[i].z = min(nvxTotal-1, centrox+radiox) - submallasDeformacion[i].x + 1;
				submallasDeformacion[i].w = min(nvyTotal-1, centroy+radioy) - submallasDeformacion[i].y + 1;
			}
		}
		ordenarFallasOkadaTriangularPorTiempo(*numFaults, LON_LAT_v, DEPTH_v, vc, LONCTRI, LATCTRI, SLIPVEC, RAKE, SLIP, defTime);
	}
#endif
	else if (*okada_flag == DEFORMATION_FROM_FILE) {
		// La deformación se aplica a la ventana de computación que viene dada por el fichero GRD que contiene la deformación
		tamf = ((int64_t) numVolumenesTotalNivel0)*sizeof(double);
		j = submallasNivel[0][0].z;
		k = submallasNivel[0][0].w;
		for (i=0; i<(*numFaults); i++) {
			leerDeformacionGRD((directorio+fich_def[i]).c_str(), &nvx, &nvy, longitudDeformacion, latitudDeformacion, datosGRD_float);
			submallasDeformacion[i].z = nvx;
			submallasDeformacion[i].w = nvy;
			if ((longitudDeformacion[0]+EPSILON < datosNivel[0][0].longitud[0]) || (longitudDeformacion[nvx-1]-EPSILON > datosNivel[0][0].longitud[j-1]) ||
				(latitudDeformacion[0]+EPSILON < datosNivel[0][0].latitud[0]) || (latitudDeformacion[nvy-1]-EPSILON > datosNivel[0][0].latitud[k-1]) ) {
				cerr << "Error in process " << id_hebra_orig << ": Okada fault " << i+1 << " is not a subset of level 0 mesh" << endl;
				liberarMemoria(*numNiveles, datosClusterCPU, datosVolumenesNivel_1, datosVolumenesNivel_2, batiOriginal,
					datosNivel, numSubmallasNivel, posCopiaNivel, refinarNivel, *bufferEnviosMPISupInf_1, *bufferEnviosMPIIzqDer_1,
					*bufferEnviosMPISupInf_2, *bufferEnviosMPIIzqDer_2, *friccionesNivel0, *posicionesVolumenesGuardado,
					*lonPuntos, *latPuntos, *okada_flag, *numFaults, deformacionNivel0, *datosGRD, id_hebra_orig);
				liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);
				return 1;
			}

			obtenerIndicePuntoNivel0(&(datosNivel[0][0]), submallasNivel[0][0], longitudDeformacion[0], latitudDeformacion[0],
				&(submallasDeformacion[i].x), &(submallasDeformacion[i].y));
			// Copiamos la deformación de datosGRD a deformacionNivel0[i]
			copiarDeformacionEnNivel0(deformacionNivel0[i], datosGRD_float, submallasDeformacion[i], *H);
		}

		ordenarFallasFicherosPorTiempo(*numFaults, deformacionNivel0, submallasDeformacion, defTime, *datosGRD, tamf);
	}

	// Leemos los puntos de guardado
	if (*leer_fichero_puntos == 1) {
		// k = Número de puntos actuales
		fich_ptos.open((directorio+fich_puntos).c_str());
		fich_ptos >> k;

		m = (*numPuntosGuardarAnt) + k;
		*lonPuntos = (double *) malloc(m*sizeof(double));
		*latPuntos = (double *) malloc(m*sizeof(double));
		*posicionesVolumenesGuardado = (int2 *) malloc(m*sizeof(int2));
		if (*posicionesVolumenesGuardado == NULL) {
			fprintf(stderr, "Error in process %d: Not enough CPU memory\n", id_hebra_orig);
			liberarMemoria(*numNiveles, datosClusterCPU, datosVolumenesNivel_1, datosVolumenesNivel_2, batiOriginal,
				datosNivel, numSubmallasNivel, posCopiaNivel, refinarNivel, *bufferEnviosMPISupInf_1, *bufferEnviosMPIIzqDer_1,
				*bufferEnviosMPISupInf_2, *bufferEnviosMPIIzqDer_2, *friccionesNivel0, *posicionesVolumenesGuardado,
				*lonPuntos, *latPuntos, *okada_flag, *numFaults, deformacionNivel0, *datosGRD, id_hebra_orig);
			liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);
			fich_ptos.close();
			if (*continuar_simulacion == 1)
				cerrarTimeSeriesOldNC();
			return 1;
		}
		if (*continuar_simulacion == 1) {
			// Cargamos las longitudes y latitudes de los puntos de la simulación anterior
			leerLongitudesYLatitudesTimeSeriesOldNC(*lonPuntos, *latPuntos);
			cerrarTimeSeriesOldNC();

			// Procesamos los puntos de la simulación anterior
			for (i=0; i<(*numPuntosGuardarAnt); i++) {
				posPunto = obtenerIndicePunto(*numNiveles, datosClusterCPU, datosNivel, submallasNivel,
								numSubmallasNivel, (*lonPuntos)[i], (*latPuntos)[i]);
				(*posicionesVolumenesGuardado)[i] = posPunto;
			}
		}
		// Procesamos los nuevos puntos
		*numPuntosGuardarTotal = *numPuntosGuardarAnt;
		for (i=0; i<k; i++) {
			fich_ptos >> lon;
			fich_ptos >> lat;
			pos = obtenerPosEnPuntosGuardado(*lonPuntos, *latPuntos, *numPuntosGuardarTotal, lon, lat);
			if (pos == -1) {
				// Añadimos el punto a la lista
				(*lonPuntos)[*numPuntosGuardarTotal] = lon;
				(*latPuntos)[*numPuntosGuardarTotal] = lat;
				posPunto = obtenerIndicePunto(*numNiveles, datosClusterCPU, datosNivel, submallasNivel,
								numSubmallasNivel, lon, lat);
				(*posicionesVolumenesGuardado)[*numPuntosGuardarTotal] = posPunto;
				(*numPuntosGuardarTotal)++;
			}
		}
		fich_ptos.close();
	}

	// Calculamos ancho y alto de volúmenes
	for (l=0; l<(*numNiveles); l++) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if (datosClusterCPU[l][j].iniy != -1) {
				tds = &(datosNivel[l][j]);
				nvyTotal = submallasNivel[l][j].w;
				delta_lon = fabs(tds->longitud[1] - tds->longitud[0]);
				for (i=0; i<nvyTotal-1; i++) {
					delta_lat = fabs(tds->latitud[i+1] - tds->latitud[i]);
					tds->anchoVolumenes[i] = delta_lon;
					tds->altoVolumenes[i] = delta_lat;
				}
				tds->anchoVolumenes[i] = delta_lon;
				tds->altoVolumenes[i] = tds->altoVolumenes[i-1];
				tds->anchoVolumenes[i+1] = delta_lon;
			}
		}
	}

	// Calculamos área y cos(fi) de volúmenes
	for (l=0; l<(*numNiveles); l++) {
		for (j=0; j<numSubmallasNivel[l]; j++) {
			if (datosClusterCPU[l][j].iniy != -1) {
				tds = &(datosNivel[l][j]);
				nvyTotal = submallasNivel[l][j].w;
				delta_lon = fabs(tds->longitud[1] - tds->longitud[0]);
				for (i=0; i<nvyTotal-1; i++) {
					delta_lat = fabs(tds->latitud[i+1] - tds->latitud[i]);
					tds->areaYCosPhi[i].x = radio_tierra*delta_lon*delta_lat*grad2rad;
					tds->areaYCosPhi[i].y = cos(tds->latitud[i]*grad2rad);
				}
				tds->areaYCosPhi[i].x = radio_tierra*delta_lon*delta_lat*grad2rad;
				tds->areaYCosPhi[i].y = cos(tds->latitud[i]*grad2rad);
			}
		}
	}

	// Marcamos las celdas refinadas en refinarNivel
	if ((*numNiveles) > 1) {
		for (l=0; l < (*numNiveles)-1; l++) {
			memset(refinarNivel[l], 0, numVolumenesNivel[l]*sizeof(bool));
			ratio = ratioRefNivel[l+1];
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					// Para cada submalla del nivel l+1, comprobamos si está dentro de la submalla
					// i del nivel l y dentro del cluster y, si es así, la procesamos
					for (j=0; j<numSubmallasNivel[l+1]; j++) {
						if ((datosClusterCPU[l+1][j].iniy != -1) && (submallaNivelSuperior[l+1][j] == i)) {
							// Marcamos las posiciones de la submalla j en el vector refinarNivel
							// asociado a la submalla i del nivel l
							inix = submallasNivel[l+1][j].x;
							iniy = submallasNivel[l+1][j].y;
							nvx = datosClusterCPU[l+1][j].numVolx;
							nvy = datosClusterCPU[l+1][j].numVoly;
							for (m=0; m<nvy; m+=ratio) {
								for (k=0; k<nvx; k+=ratio) {
									pos = (iniy + datosClusterCPU[l+1][j].iniy + m)/ratio - datosClusterCPU[l][i].iniy;
									pos = pos_ini + pos*datosClusterCPU[l][i].numVolx + ((inix + datosClusterCPU[l+1][j].inix + k)/ratio - datosClusterCPU[l][i].inix);
									refinarNivel[l][pos] = true;
								}
							}
						}
					}
					pos_ini += (datosClusterCPU[l][i].numVolx + 4)*(datosClusterCPU[l][i].numVoly + 4);
				}
			}
		}
	}

	// Asignamos las posiciones de copia de las celdas fantasma de las submallas
	for (l=1; l<(*numNiveles); l++) {
		for (i=0; i<numVolumenesNivel[l]; i++)
			posCopiaNivel[l][i] = -1;
		pos_ini = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				inix = submallasNivel[l][i].x;
				iniy = submallasNivel[l][i].y;
				nvxTotal = submallasNivel[l][i].z;
				nvyTotal = submallasNivel[l][i].w;
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				// xini, yini: = índices iniciales en x e y para procesar las celdas fantasma de la submalla i
				// xfin, yfin: = índices finales en x e y para procesar las celdas fantasma de la submalla i
				int xini = ((datosClusterCPU[l][i].inix == 0) ? -2 : datosClusterCPU[l][i].inix);
				int yini = ((datosClusterCPU[l][i].iniy == 0) ? -2 : datosClusterCPU[l][i].iniy);
				int xfin = ((datosClusterCPU[l][i].inix + nvx == nvxTotal) ? nvxTotal+2 : datosClusterCPU[l][i].inix + nvx);
				int yfin = ((datosClusterCPU[l][i].iniy + nvy == nvyTotal) ? nvyTotal+2 : datosClusterCPU[l][i].iniy + nvy);
				for (j=yini; j<yfin; j++) {
					for (k=xini; k<xfin; k++) {
						if ((j < 0) || (j >= nvyTotal) || (k < 0) || (k >= nvxTotal)) {
							pos = posicionEnSubmallas(datosClusterCPU[l], inix+k, iniy+j, submallasNivel[l], numSubmallasNivel[l],
									submallaNivelSuperior[l][i], submallaNivelSuperior[l]);
							if (pos >= 0)
								posCopiaNivel[l][pos_ini + (j+2-datosClusterCPU[l][i].iniy)*(nvx+4) + (k+2-datosClusterCPU[l][i].inix)] = pos;
						}
					}
				}
				pos_ini += (nvx + 4)*(nvy + 4);
			}
		}
	}

	// Corregimos los valores de profundidad, si hay alguna negativa
	if (*Hmin_global < 0.0) {
		for (l=0; l<(*numNiveles); l++) {
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					// inix e iniy: índices a partir del cuales se guardan los datos en datosVolumenes
					inix = ((datosClusterCPU[l][i].inix == 0) ? 2 : 0);
					iniy = ((datosClusterCPU[l][i].iniy == 0) ? 2 : 0);
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					num_vols_leerx = datosClusterCPU[l][i].numVolsLeerX;
					num_vols_leery = datosClusterCPU[l][i].numVolsLeerY;
					for (j=iniy; j<iniy+num_vols_leery; j++) {
						for (k=inix; k<inix+num_vols_leerx; k++) {
							pos = pos_ini + j*(nvx+4) + k;
							datosVolumenesNivel_1[l][pos].y -= *Hmin_global;
						}
						m++;
					}
					pos_ini += (nvx + 4)*(nvy + 4);
				}
			}
		}
	}
	else {
		*Hmin_global = 0.0;
	}

	if (*continuar_simulacion == 1) {
		// Continuación de una simulación anterior
		// Cargamos el estado inicial del fichero NetCDF resultado
		for (l=0; l<(*numNiveles); l++) {
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				ini_leerx = datosClusterCPU[l][i].iniLeerX;
				ini_leery = datosClusterCPU[l][i].iniLeerY;
				num_vols_leerx = datosClusterCPU[l][i].numVolsLeerX;
				num_vols_leery = datosClusterCPU[l][i].numVolsLeerY;
				if (datosClusterCPU[l][i].iniy != -1) {
					// Copiamos los datos en datosVolumenesNivel
					abrirGRD(((prefijo[l][i])+".nc").c_str(), l, i, comunicadores[l][i]);
					inix = ((datosClusterCPU[l][i].inix == 0) ? 2 : 0);
					iniy = ((datosClusterCPU[l][i].iniy == 0) ? 2 : 0);
					// eta
					leerEtaNetCDF(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, numEstadoNetCDF[l]-1, datosGRD_float);
					for (j=0; j<num_vols_leery; j++) {
						for (k=0; k<num_vols_leerx; k++) {
							pos = pos_ini + (iniy+j)*(nvx+4) + inix+k;
							val = (double) (datosGRD_float[j*num_vols_leerx + k]);
							val = val/(*H) + datosVolumenesNivel_1[l][pos].y + (*Hmin_global);  // h = eta+H
							val = max(val, 0.0);
							datosVolumenesNivel_1[l][pos].x = val;
						}
					}
					// qx
					leerUxNetCDF(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, numEstadoNetCDF[l]-1, datosGRD_float);
					for (j=0; j<num_vols_leery; j++) {
						for (k=0; k<num_vols_leerx; k++) {
							pos = pos_ini + (iniy+j)*(nvx+4) + inix+k;
							val = datosVolumenesNivel_1[l][pos].x;  // h
							val *= datosGRD_float[j*num_vols_leerx + k]*(*H);  // qx = h*ux
							datosVolumenesNivel_2[l][pos].x = val/(*Q);
						}
					}
					// qy
					leerUyNetCDF(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, numEstadoNetCDF[l]-1, datosGRD_float);
					for (j=0; j<num_vols_leery; j++) {
						for (k=0; k<num_vols_leerx; k++) {
							pos = pos_ini + (iniy+j)*(nvx+4) + inix+k;
							val = datosVolumenesNivel_1[l][pos].x;  // h
							val *= datosGRD_float[j*num_vols_leerx + k]*(*H);  // qy = h*uy
							datosVolumenesNivel_2[l][pos].y = val/(*Q);
						}
					}
					cerrarGRD(l, i);
					pos_ini += (nvx + 4)*(nvy + 4);
				}
			}
		}
	}
	else if (*okada_flag == SEA_SURFACE_FROM_FILE) {
		// Nueva simulación
		// Leemos estado inicial de fichero
		nvxTotal = submallasNivel[0][0].z;
		nvyTotal = submallasNivel[0][0].w;
		nvx = datosClusterCPU[0][0].numVolx;
		ini_leerx = datosClusterCPU[0][0].iniLeerX;
		ini_leery = datosClusterCPU[0][0].iniLeerY;
		num_vols_leerx = datosClusterCPU[0][0].numVolsLeerX;
		num_vols_leery = datosClusterCPU[0][0].numVolsLeerY;
		abrirGRD((directorio+fich_est[0][0]).c_str(), 0, 0, comunicadores[0][0]);
		leerEtaGRD(0, 0, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, datosGRD_float);
		cerrarGRD(0, 0);
		// inix, iniy: coordenadas x, y de datosVolumenesNivel[0] (empezando por la primera) a partir de la cual se guardan los datos
		inix = ((id_hebraX == 0) ? 2 : 0);
		iniy = ((id_hebraY == 0) ? 2 : 0);
		for (j=0; j<num_vols_leery; j++) {
			for (k=0; k<num_vols_leerx; k++) {
				pos = iniy*(nvx+4) + inix+k;
				val = (double) datosGRD_float[j*num_vols_leerx + k];
				val = val/(*H) + datosVolumenesNivel_1[0][pos].y + (*Hmin_global);  // h = eta+H
				val = max(val, 0.0);                                
				datosVolumenesNivel_1[0][pos].x = val;
				datosVolumenesNivel_2[0][pos].x = 0.0;
				datosVolumenesNivel_2[0][pos].y = 0.0;
			}
			iniy++;
		}
		for (l=1; l<(*numNiveles); l++) {
			pos_ini = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				nvxTotal = submallasNivel[l][i].z;
				nvyTotal = submallasNivel[l][i].w;
				nvx = datosClusterCPU[l][i].numVolx;
				if (datosClusterCPU[l][i].iniy != -1) {
					ini_leerx = datosClusterCPU[l][i].iniLeerX;
					ini_leery = datosClusterCPU[l][i].iniLeerY;
					num_vols_leerx = datosClusterCPU[l][i].numVolsLeerX;
					num_vols_leery = datosClusterCPU[l][i].numVolsLeerY;
					abrirGRD((directorio+fich_est[l][i]).c_str(), l, i, comunicadores[l][i]);
					leerEtaGRD(l, i, ini_leerx, ini_leery, num_vols_leerx, num_vols_leery, datosGRD_float);
					cerrarGRD(l, i);
					// inix, iniy: coordenadas x, y de datosVolumenesNivel[l] (empezando por la primera)
					// a partir de la cual se guardan los datos
					inix = ((datosClusterCPU[l][i].inix == 0) ? 2 : 0);
					iniy = ((datosClusterCPU[l][i].iniy == 0) ? 2 : 0);
					for (j=0; j<num_vols_leery; j++) {
						for (k=0; k<num_vols_leerx; k++) {
							pos = pos_ini + iniy*(nvx+4) + inix+k;
							val = (double) datosGRD_float[j*num_vols_leerx + k];
							val = val/(*H) + datosVolumenesNivel_1[l][pos].y + (*Hmin_global);  // h = eta+H
							val = max(val, 0.0);
							datosVolumenesNivel_1[l][pos].x = val;
							datosVolumenesNivel_2[l][pos].x = 0.0;
							datosVolumenesNivel_2[l][pos].y = 0.0;
						}
						iniy++;
					}
					pos_ini += (nvx + 4)*(datosClusterCPU[l][i].numVoly + 4);
				}
			}
		}
	}

	liberarMemoriaDeformacion(longitudDeformacion, latitudDeformacion);

	return 0;
}

void mostrarDatosProblema(string version, int numNiveles, tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int okada_flag,
			int kajiura_flag, double depth_kajiura, string fich_okada, int numFaults, int numVolxTotalNivel0, int numVolyTotalNivel0,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double tiempo_tot, double *tiempoGuardarNetCDF,
			double tiempoGuardarSeries, double CFL, int tipo_friccion, string fich_friccion, double *friccionesNivel0, double vmax,
			double epsilon_h, double hpos, double *cvisNivel, int *ratioRefNivel, double L, double H, double Q, double T,
			int num_procs_orig, int id_hebra_orig, char *fich_ent)
{
	int i, l;
	int num_volumenes;
	int nvx, nvy;
	char cadena[256];

	if (id_hebra_orig == 0) {
		cout << "/*************************************************************" << endl;
		cout << " Tsunami-HySEA v" << version << " Monte Carlo Edition" << endl;
		cout << " Copyright (C) 2010-2026 Universidad de Malaga                " << endl;
		cout << " (EDANYA Research Group), Spain. https://www.uma.es/edanya    " << endl;
		cout << "                                                              " << endl;
		cout << " Free for noncommercial use under the PolyForm Noncommercial  " << endl;
		cout << " License 1.0.0. Commercial use requires a license from the    " << endl;
		cout << " Universidad de Malaga (contact: edanya@uma.es).              " << endl;
		cout << " See LICENSE and LICENSING.md, or visit                       " << endl;
		cout << " https://polyformproject.org/licenses/noncommercial/1.0.0     " << endl;
		cout << "*************************************************************/" << endl;
		cout << endl;
		cout << num_procs_orig << endl;
	}
	MPI_Barrier(MPI_COMM_WORLD);

	num_volumenes = numVolxTotalNivel0*numVolyTotalNivel0;
	for (l=1; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			nvx = submallasNivel[l][i].z;
			nvy = submallasNivel[l][i].w;
			num_volumenes += nvx*nvy;
		}
	}
	if (okada_flag == SEA_SURFACE_FROM_FILE) {
		sprintf(cadena, "Process %d; File: %s; Init: Sea surface displacement; levels: %d; volumes: %d; simulation time: %.2f sec\n",
			id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
	}
#if (INGV == 1)
	else if (okada_flag == OKADA_STANDARD) {
		if (kajiura_flag == 1) {
			sprintf(cadena, "Process %d; File: %s; Init: Standard Okada with Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
		else {
			sprintf(cadena, "Process %d; File: %s; Init: Standard Okada without Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
	}
	else if (okada_flag == OKADA_STANDARD_FROM_FILE) {
		if (kajiura_flag == 1) {
			sprintf(cadena, "Process %d; File: %s; Init: Standard Okada with Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
		else {
			sprintf(cadena, "Process %d; File: %s; Init: Standard Okada without Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
	}
	else if (okada_flag == OKADA_TRIANGULAR) {
		if (kajiura_flag == 1) {
			sprintf(cadena, "Process %d; File: %s; Init: Triangular Okada with Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
		else {
			sprintf(cadena, "Process %d; File: %s; Init: Triangular Okada without Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
	}
	else if (okada_flag == OKADA_TRIANGULAR_FROM_FILE) {
		if (kajiura_flag == 1) {
			sprintf(cadena, "Process %d; File: %s; Init: Triangular Okada with Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
		else {
			sprintf(cadena, "Process %d; File: %s; Init: Triangular Okada without Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
	}
	else if (okada_flag == DEFORMATION_FROM_FILE) {
		if (kajiura_flag == 1) {
			sprintf(cadena, "Process %d; File: %s; Init: Sea floor deformation with Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
		else {
			sprintf(cadena, "Process %d; File: %s; Init: Sea floor deformation without Kajiura filter; levels: %d; volumes: %d; simulation time: %.2f sec\n",
				id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
		}
	}
	else if (okada_flag == GAUSSIAN) {
		sprintf(cadena, "Process %d; File: %s; Init: Gaussian; levels: %d; volumes: %d; simulation time: %.2f sec\n",
			id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
	}
#else
	else if (okada_flag == OKADA_STANDARD) {
		sprintf(cadena, "Process %d; File: %s; Init: Standard Okada; levels: %d; volumes: %d; simulation time: %.2f sec\n",
			id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
	}
	else if (okada_flag == OKADA_STANDARD_FROM_FILE) {
		sprintf(cadena, "Process %d; File: %s; Init: Standard Okada; levels: %d; volumes: %d; simulation time: %.2f sec\n",
			id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
	}
	else if (okada_flag == DEFORMATION_FROM_FILE) {
		sprintf(cadena, "Process %d; File: %s; Init: Sea floor deformation; levels: %d; volumes: %d; simulation time: %.2f sec\n",
			id_hebra_orig, fich_ent, numNiveles, num_volumenes, tiempo_tot*T);
	}
#endif
	cout << cadena;
}

#endif

