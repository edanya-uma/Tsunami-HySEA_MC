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

#ifndef _ARISTAVER_KERNEL_H_
#define _ARISTAVER_KERNEL_H_

#include "AristaCommon.cu"

__device__ void procesarAristaVer_2s_1step(double h0, double h1, double q0x, double longitud, double area0,
				double area1, double delta_T, double2 *d_acumulador_1, int pos_vol0, int pos_vol1, double cosPhi0)
{
	double Fmenos2s;

	Fmenos2s = q0x*longitud/cosPhi0;
	positividad(h0, h1, delta_T, area0, area1, &Fmenos2s);

	if (pos_vol0 != -1)
		d_acumulador_1[pos_vol0].x -= Fmenos2s;
	if (pos_vol1 != -1)
		d_acumulador_1[pos_vol1].x += Fmenos2s;
}

__device__ void procesarAristaVer_2s_waf_1step(double h0m, double h0, double h1, double h1p, double q0x, double q1x,
				double H0m, double H0, double H1, double H1p, double normal, double longitud, double area0, double area1,
				double delta_T, double2 *d_acumulador_1, int pos_vol0, int pos_vol1, double epsilon_h, double cosPhi0,
				double hpos, bool alfa_cero, double *Fmas2s, double *Fmenos2s, bool *flujos_cero)
{
	double Fmenoswaf;
	double q0n, q1n;
	double eta0m, eta0, eta1, eta1p;
	double hij, uijn;
	double a0, c0, maxheps;
	double aut1, aut2, max_autovalor;
	double h0rg, h1rg;
	double u0n, u1n;
	double sqrt_h0, sqrt_h1, Hm, deta;
	double alr, blr;
	double sgL, sgR;
	double xiL, xiR;
	double val, alfa;
	double ilcos = longitud/cosPhi0;

	if ((h0 >= EPSILON) || (h1 >= EPSILON)) {
		*flujos_cero = false;
		q0n = q0x*normal;
		q1n = q1x*normal;
		hij = 0.5*(h0 + h1);

		eta0m = h0m - H0m;
		eta0  = h0 - H0;
		eta1  = h1 - H1;
		eta1p = h1p - H1p;
		tratamientoSecoMojado(h0, h1, eta0, eta1, H0, H1, epsilon_h, &q0n, &q1n);

		maxheps = max(h0,epsilon_h);
		h0rg = M_SQRT2*h0 / sqrt(h0*h0*h0*h0 + maxheps*maxheps*maxheps*maxheps);
		u0n = h0rg*q0n;
		maxheps = max(h1,epsilon_h);
		h1rg = M_SQRT2*h1 / sqrt(h1*h1*h1*h1 + maxheps*maxheps*maxheps*maxheps);
		u1n = h1rg*q1n;
		q0n = u0n*h0;
		q1n = u1n*h1;
		*Fmenos2s = ilcos*q0n*normal;

		sqrt_h0 = sqrt(h0);
		sqrt_h1 = sqrt(h1);
		uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);

		val = (2.0*ilcos*delta_T) / (area0 + area1);
		c0 = sqrt(hij);
		aut1 = min(uijn-c0, u0n-sqrt_h0);
		aut2 = max(uijn+c0, u1n+sqrt_h1);
		max_autovalor = max(fabs(aut2), fabs(aut1));

		if (alfa_cero)
			xiL = xiR = 0.0;
		else {
			xiL = limitador_monotono(eta0m,eta0,eta1,eta1p,aut1);
			xiR = limitador_monotono(eta0m,eta0,eta1,eta1p,aut2);
		}

		if (fabs(aut1-aut2) >= EPSILON) {
			sgL = 1.0*(aut1>0.0) - 1.0*(aut1<0.0);
			sgR = 1.0*(aut2>0.0) - 1.0*(aut2<0.0);
			alr = sgL*(1.0-xiL) + val*aut1*xiL;
			blr = sgR*(1.0-xiR) + val*aut2*xiR;
			a0 = (alr-blr)*(aut1*aut2)/(aut2-aut1);
		}
		else {
			a0 = max_autovalor;
		}

		Hm = min(H0,H1);
		deta = max(eta1 + Hm, 0.0) - max(eta0 + Hm, 0.0);
		Fmenoswaf = 0.5*(q1n + q0n - a0*deta)*ilcos;

		if (alfa_cero)
			alfa = 0.0;
		else
			alfa = (1.0/(1.0 + exp(-15.0*(1.0 - 0.5*hpos/(hij+EPSILON)))))*(hij < hpos) + 1.0*(hij >= hpos);

		*Fmenos2s = alfa*(*Fmenos2s) + (1.0-alfa)*Fmenoswaf;
		positividad(h0, h1, delta_T, area0, area1, Fmenos2s);
		*Fmas2s = -(*Fmenos2s);

		if (pos_vol0 != -1)
			d_acumulador_1[pos_vol0].x -= *Fmenos2s;
		if (pos_vol1 != -1)
			d_acumulador_1[pos_vol1].x += *Fmenos2s;
	}
	else {
		*flujos_cero = true;
	}
}

__device__ void procesarAristaVer_2s_2step(TVec3 *W0, TVec3 *W1, double H0, double H1, double2 *d_acumulador_1, double2 *d_acumulador_2,
				int pos_vol0, int pos_vol1, double CFL, double cosPhi0, double longitud, double delta_T,
				double area0, double area1, double cvis)
{
	TVec2 Fmenos2s, Fmas2s;
	double2 acum;
	double hij, Hm, u0n, u1n;
	double sqrt_h0, sqrt_h1, uijn;
	double max_autovalor, deta;
	double cd, val, DES, a0, c0;
	double ilcos = longitud/cosPhi0;

	hij = 0.5*(W0->x + W1->x);
	Hm = min(H0,H1);
	u0n = W0->y/W0->x;
	u1n = W1->y/W1->x;
	sqrt_h0 = sqrt(W0->x);
	sqrt_h1 = sqrt(W1->x);
	uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);
	c0 = sqrt(hij);
	max_autovalor = fabs(uijn) + c0;
	deta = max(W1->x - H1 + Hm, 0.0) - max(W0->x - H0 + Hm, 0.0);

	if (uijn < 0.0) {
		Fmenos2s.x = u1n*W1->y*ilcos;
		Fmas2s.x = -Fmenos2s.x;
		Fmenos2s.x += hij*deta*ilcos;
		Fmenos2s.y = u1n*W1->z*ilcos;
		Fmas2s.y = -Fmenos2s.y;
	}
	else {
		Fmenos2s.x = u0n*W0->y*ilcos;
		Fmas2s.x = -Fmenos2s.x;
		Fmenos2s.x += hij*deta*ilcos;
		Fmenos2s.y = u0n*W0->z*ilcos;
		Fmas2s.y = -Fmenos2s.y;
	}

/*	dtloc=CFL*(area0+area1)/(2.0*ilcos*c0);
	dtloc=min(dtloc,delta_T);
	cd=0.5*(1.0-cvis)/(1.0+exp(-20.0*(1.0-hpos/hij))))*delta_T/dtloc;*/
	cd = 0.5*(1.0-cvis);

	val = (2.0*ilcos*delta_T) / (area0 + area1);
	DES = cd*val*max_autovalor*max_autovalor*(W1->y-W0->y)*ilcos;
	Fmenos2s.x -= DES;
	Fmas2s.x += DES;

	a0 = ilcos*max_autovalor;
	if (pos_vol0 != -1) {
		d_acumulador_1[pos_vol0].y += a0;
		acum = d_acumulador_2[pos_vol0];
		acum.x -= Fmenos2s.x;
		acum.y -= Fmenos2s.y;
		d_acumulador_2[pos_vol0] = acum;
	}

	if (pos_vol1 != -1) {
		d_acumulador_1[pos_vol1].y += a0;
		acum = d_acumulador_2[pos_vol1];
		acum.x -= Fmas2s.x;
		acum.y -= Fmas2s.y;
		d_acumulador_2[pos_vol1] = acum;
	}
}

__device__ void procesarAristaVer_2s_waf_2step(TVec3* W0m, TVec3 *W0, TVec3 *W1, TVec3* W1p, double H0m,
				double H0, double H1, double H1p, double normal, double longitud, double area0, double area1,
				double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2, int pos_vol0, int pos_vol1,
				double CFL, double epsilon_h, double cosPhi0, double cvis, double hpos, bool alfa_cero,
				TVec2 *Fmas2, TVec2 *Fmenos2, bool *flujos_cero)
{
	TVec2 DES;
	TVec3 Fmas3, Fmenos3;
	TVec3 Fmas2s, Fmenos2s;
	TVec2 fl0, fl1;
	double2 acum;
	double hij, uijn, uijt,h0,h1;
	double a0, a1, c0, maxheps;
	double aut1, aut2, max_autovalor;
	double h0rg, h1rg;
	double u0n, u1n;
	double q0mt, q0t, q1t, q1pt;
	double sqrt_h0, sqrt_h1, Hm, deta, dq;
	TVec2 W0_rot, W1_rot;
	double eta0m, eta0, eta1, eta1p;
	double h0m, h1p;
	double p0m, p0, p1, p1p;
	double alr, blr;
	double sgL, sgR;
	double xiL, xiR;
	double val, aux;
	double cd, alfa, des;
	double ilcos = longitud/cosPhi0;

    if ((W0->x > EPSILON) || (W1->x >EPSILON)) {
		*flujos_cero = false;
        h0 = W0_rot.x = W0->x;
        W0_rot.y = W0->y*normal;
        h1 = W1_rot.x = W1->x;
        W1_rot.y = W1->y*normal;
        hij = 0.5*(h0 + h1);
        h1p = W1p->x;
        h0m = W0m->x;
        eta0m = h0m - H0m;
        eta0  = h0 - H0;
        eta1  = h1 - H1;
        eta1p = h1p - H1p;
        
        tratamientoSecoMojado(h0, h1, eta0, eta1, H0, H1, epsilon_h, &(W0_rot.y), &(W1_rot.y));

        maxheps = max(h0,epsilon_h);
        h0rg = M_SQRT2*h0 / sqrt(h0*h0*h0*h0 + maxheps*maxheps*maxheps*maxheps);
        u0n = h0rg*W0_rot.y;
        maxheps = max(h1,epsilon_h);
        h1rg = M_SQRT2*h1 / sqrt(h1*h1*h1*h1 + maxheps*maxheps*maxheps*maxheps);
        u1n = h1rg*W1_rot.y;
        W0_rot.y = u0n*h0;
        W1_rot.y = u1n*h1;

        sqrt_h0 = sqrt(h0);
        sqrt_h1 = sqrt(h1);
        uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);

        val = (2.0*ilcos*delta_T) / (area0 + area1);
        c0 = sqrt(hij);
        aut1 = min(uijn-c0, u0n-sqrt_h0);
        aut2 = max(uijn+c0, u1n+sqrt_h1);
        max_autovalor = max(fabs(aut2), fabs(aut1));

        fl1.x = W1_rot.y;
        fl1.y = u1n*W1_rot.y;
        fl0.x = W0_rot.y;
        fl0.y = u0n*W0_rot.y;
        dq = fl1.x-fl0.x;

        Hm = min(H0,H1);
        deta = max(eta1 + Hm, 0.0) - max(eta0 + Hm, 0.0);
        if (uijn < 0.0) {
            Fmenos2s.y = u1n*W1_rot.y*ilcos*normal;
            Fmas2s.y = -Fmenos2s.y;
            Fmenos2s.y += hij*deta*ilcos;
            Fmenos2s.z = u1n*W1->z*ilcos;
            Fmas2s.z = -Fmenos2s.z;
        }
        else {
            Fmenos2s.y = u0n*W0_rot.y*ilcos*normal;
            Fmas2s.y = -Fmenos2s.y;
            Fmenos2s.y += hij*deta*ilcos;
            Fmenos2s.z = u0n*W0->z*ilcos;
            Fmas2s.z = -Fmenos2s.z;
        }

/*      dtloc=CFL*(area0+area1)/(2.0*ilcos*c0);
        dtloc=min(dtloc,delta_T);
        cd=0.5*(1.0-cvis/(1.0+exp(-20.0*(1.0-hpos/h1ij))))*delta_T/dtloc;*/
        cd = 0.5*(1.0-cvis/(1.0+exp(-20.0*(1.0-hpos/hij))));

        des = cd*val*max_autovalor*max_autovalor*dq*ilcos*normal;
        Fmenos2s.y -= des;
        Fmas2s.y += des;

        if (alfa_cero)
            xiL = xiR = 0.0;
        else {
            xiL = limitador_monotono(eta0m,eta0,eta1,eta1p,aut1);
            xiR = limitador_monotono(eta0m,eta0,eta1,eta1p,aut2);
        }

        if (fabs(aut1-aut2) >= EPSILON) {
            sgL = 1.0*(aut1>0.0) - 1.0*(aut1<0.0);
            sgR = 1.0*(aut2>0.0) - 1.0*(aut2<0.0);
            alr = sgL*(1.0-xiL) + val*aut1*xiL;
            blr = sgR*(1.0-xiR) + val*aut2*xiR;
            aux = 1.0/(aut2-aut1);
            a0 = (alr-blr)*(aut1*aut2)*aux;
            a1 = (blr*aut2-alr*aut1)*aux;
        }
        else {
            a0 = max_autovalor;
            a1 = 0.0;
        }

        Fmenos2->x = Fmas2->x = 0.5*dq;
        Fmenos2->y = Fmas2->y = 0.5*(fl1.y-fl0.y + hij*deta);
        DES.x = 0.5*a0*deta;
        DES.y = 0.5*a0*dq + a1*Fmenos2->y;
        // Flujo menos
        Fmenos2->x += fl0.x-DES.x;
        Fmenos2->y += fl0.y-DES.y;
        // Flujo mas
        Fmas2->x += DES.x-fl1.x;
        Fmas2->y += DES.y-fl1.y;

        Fmenos2->x *= ilcos;
        Fmenos2->y *= ilcos;
        Fmas2->x *= ilcos;
        Fmas2->y *= ilcos;

        q0mt = W0m->z*normal;
        q0t = W0->z*normal;
        q1t = W1->z*normal;
        q1pt = W1p->z*normal;
        maxheps = max(h0m,epsilon_h);
        p0m = M_SQRT2*h0m*q0mt / sqrt(h0m*h0m*h0m*h0m + maxheps*maxheps*maxheps*maxheps);
        p0 = u0n = h0rg*q0t;
        p1 = u1n = h1rg*q1t;
        maxheps = max(h1p,epsilon_h);
        p1p = M_SQRT2*h1p*q1pt / sqrt(h1p*h1p*h1p*h1p + maxheps*maxheps*maxheps*maxheps);

        a0 = -1.0*(Fmenos2->x<0.0) + 1.0*(Fmenos2->x>0.0);  // sgn(F)
        uijn = fabs(uijn)*a0;
        if (alfa_cero)
            xiL = 0.0;
        else
            xiL = limitador_monotono(p0m, p0, p1, p1p, uijn);
        uijt = 0.5*(u0n+u1n) - 0.5*((1.0-xiL)*a0 + xiL*uijn*val)*(u1n-u0n);

        aux = Fmenos2->x*uijt;
        Fmas3.y = Fmas2->y*normal;
        Fmas3.z = -aux*normal;
        Fmenos3.y = Fmenos2->y*normal;
        Fmenos3.z = aux*normal;

        if (alfa_cero)
            alfa = 0.0;
        else
            alfa = (1.0/(1.0 + exp(-15.0*(1.0 - 0.5*hpos/(hij+EPSILON)))))*(hij < hpos) + 1.0*(hij >= hpos);

        Fmenos2->x = alfa*Fmenos2s.y + (1.0-alfa)*Fmenos3.y;
        Fmenos2->y = alfa*Fmenos2s.z + (1.0-alfa)*Fmenos3.z;
			
        Fmas2->x = alfa*Fmas2s.y + (1.0-alfa)*Fmas3.y;
        Fmas2->y = alfa*Fmas2s.z + (1.0-alfa)*Fmas3.z;

        if (max_autovalor < epsilon_h)
            max_autovalor += epsilon_h;

		a0 = ilcos*max_autovalor;
		if (pos_vol0 != -1) {
			d_acumulador_1[pos_vol0].y += a0;
			acum = d_acumulador_2[pos_vol0];
			acum.x -= Fmenos2->x;
			acum.y -= Fmenos2->y;
			d_acumulador_2[pos_vol0] = acum;
		}

		if (pos_vol1 != -1) {
			d_acumulador_1[pos_vol1].y += a0;
			acum = d_acumulador_2[pos_vol1];
			acum.x -= Fmas2->x;
			acum.y -= Fmas2->y;
			d_acumulador_2[pos_vol1] = acum;
		}
	}
	else {
		*flujos_cero = true;
	}
}

/****************************/
/* Procesar aristas nivel 0 */
/****************************/

// PASO 1

// Nota: esta función solo funciona bien para tipo=2. Si tipo=1, habría que evitar que escriba
// en posiciones del acumulador que se salen del cluster
__global__ void procesarAristasVerNivel0Paso1GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, bool *d_refinarNivel0,
				double *d_correccionEtaNivel0, double CFL, double epsilon_h, double hpos, int tipo,
				int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0, front;
	double H0m, H0, H1, H1p, aux;
	double h0m, h0, h1, h1p;
	double q0x, q1x;
	double cosPhi0;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	if ((pos_x_hebra <= num_volx) && (pos_y_hebra < num_voly)) {
		pos_vol0 = pos_y_hebra*num_volx + pos_x_hebra-1;
		pos_vol1 = pos_vol0 + 1;
		longitud = d_altoVolumenes[pos_y_hebra];
		datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
		area0 = datos_vol.x;
		cosPhi0 = datos_vol.y;
		area1 = area0;
		normal = 1.0;
		front = 0;

		ppv = pos_x_hebra-1;
		ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0 = datos_vol.x;
		H0 = datos_vol.y;
		q0x = d_datosVolumenes_2[pos].x;
		if ((ppv < 0) && (id_hebraX == 0)) {
			// Condición de contorno
			q0x *= borde1;
			pos_vol0 = pos_y_hebra*num_volx;
			pos_vol1 = -1;
			normal = -1.0;
			front = 1;
		}
		ppv = pos_x_hebra;
		ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1 = datos_vol.x;
		H1 = datos_vol.y;
		q1x = d_datosVolumenes_2[pos].x;
		if ((ppv >= num_volx) && ultima_hebraX) {
			// Condición de contorno
			q1x *= borde2;
			pos_vol0 = (pos_y_hebra+1)*num_volx - 1;
			pos_vol1 = -1; 
		}

		ppv = pos_x_hebra-2;
		ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0m = datos_vol.x;
		H0m = datos_vol.y;

		ppv = pos_x_hebra+1;
		ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1p = datos_vol.x;
		H1p = datos_vol.y;

		// Comprobamos si hay que aplicar corrección
		if ((numNiveles > 1) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel0[pos_vol0];
			refinar_vol1 = d_refinarNivel0[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_x_hebra < 2) && (id_hebraX == 0)) || ((pos_x_hebra > num_volx-2) && ultima_hebraX) || corregir) ? true : false);
		if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
			procesarAristaVer_2s_1step(h0, h1, q0x, longitud, area0, area1,
				delta_T, d_acumulador_1, pos_vol0, pos_vol1, cosPhi0);
		}
		else {
			if (front == 1) {
				// Frontera izquierda.
				// Intercambiamos W0m por W1p, y W0 por W1
				aux = H0m; H0m = H1p; H1p = aux;
				aux = H0;  H0 = H1;   H1 = aux;
				aux = h0m; h0m = h1p; h1p = aux;
				aux = h0;  h0 = h1;   h1 = aux;
				aux = q0x; q0x = q1x; q1x = aux;
			}

			procesarAristaVer_2s_waf_1step(h0m, h0, h1, h1p, q0x, q1x, H0m, H0, H1, H1p, normal,
				longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
				cosPhi0, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
		}
		if ((corregir == 1) && (! flujos_cero))
			escribirCorreccionVol0DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol0, Fmenos, delta_T, area0);
		else if ((corregir == 2) && (! flujos_cero))
			escribirCorreccionVol1DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol1, Fmas, delta_T, area1);
	}
}

// tipo debe ser 1 (primer grupo de aristas verticales)
__global__ void procesarAristasVerParesNoComNivel0Paso1GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, bool *d_refinarNivel0,
				double *d_correccionEtaNivel0, double CFL, double epsilon_h, double hpos, int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	double H0m, H0, H1, H1p, aux;
	double h0m, h0, h1, h1p;
	double q0x, q1x;
	double cosPhi0;
	bool front_izq, front_der;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;

	if ((pos_x_hebra <= num_volx) && (pos_y_hebra < num_voly)) {
		front_izq = ( ((pos_x_hebra == 0) && (id_hebraX == 0)) ? true : false);
		front_der = ( ((pos_x_hebra >= num_volx) && ultima_hebraX) ? true : false);

		if (front_izq || front_der || ((pos_x_hebra > 0) && (pos_x_hebra < num_volx))) {
			pos_vol0 = pos_y_hebra*num_volx + pos_x_hebra-1;
			pos_vol1 = pos_vol0 + 1;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = pos_x_hebra-1;
			ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			q0x = d_datosVolumenes_2[pos].x;
			if (front_izq) {
				// Condición de contorno
				q0x *= borde1;
				pos_vol0 = pos_y_hebra*num_volx;
				pos_vol1 = -1;
				normal = -1.0;
			}
			ppv = pos_x_hebra;
			ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			q1x = d_datosVolumenes_2[pos].x;
			if (front_der) {
				// Condición de contorno
				q1x *= borde2;
				pos_vol0 = (pos_y_hebra+1)*num_volx - 1;
				pos_vol1 = -1; 
			}

			ppv = pos_x_hebra-2;
			ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = pos_x_hebra+1;
			ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			// Comprobamos si hay que aplicar corrección
			if ((numNiveles > 1) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel0[pos_vol0];
				refinar_vol1 = d_refinarNivel0[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_x_hebra < 2) && (id_hebraX == 0)) || ((pos_x_hebra > num_volx-2) && ultima_hebraX) || corregir) ? true : false);
			if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
				procesarAristaVer_2s_1step(h0, h1, q0x, longitud, area0, area1,
					delta_T, d_acumulador_1, pos_vol0, pos_vol1, cosPhi0);
			}
			else {
				if (front_izq) {
					// Frontera izquierda.
					// Intercambiamos W0m por W1p, y W0 por W1
					aux = H0m; H0m = H1p; H1p = aux;
					aux = H0;  H0 = H1;   H1 = aux;
					aux = h0m; h0m = h1p; h1p = aux;
					aux = h0;  h0 = h1;   h1 = aux;
					aux = q0x; q0x = q1x; q1x = aux;
				}

				procesarAristaVer_2s_waf_1step(h0m, h0, h1, h1p, q0x, q1x, H0m, H0, H1, H1p, normal,
					longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
					cosPhi0, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
			}
			if ((corregir == 1) && (! flujos_cero))
				escribirCorreccionVol0DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol0, Fmenos, delta_T, area0);
			else if ((corregir == 2) && (! flujos_cero))
				escribirCorreccionVol1DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol1, Fmas, delta_T, area1);
		}
	}
}

// tipo debe ser 1 (primer grupo de aristas verticales)
__global__ void procesarAristasVerParesComNivel0Paso1GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double delta_T, double2 *d_acumulador_1, double CFL, double epsilon_h, double hpos, int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	int pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0x, q1x;
	double cosPhi0;

	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI_COM + threadIdx.y;
	// threadIdx.x es 0 o 1 (la anchura del bloque de hebras es 2)

	if (pos_y_hebra < num_voly) {
		if ((id_hebraX != 0) && (threadIdx.x == 0)) {
			// Arista de comunicación izquierda
			pos_vol0 = -1;
			pos_vol1 = pos_y_hebra*num_volx;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = -1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			q0x = d_datosVolumenes_2[pos].x;

			ppv = 0;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			q1x = d_datosVolumenes_2[pos].x;

			ppv = -2;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = 1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaVer_2s_1step(h0, h1, q0x, longitud, area0, area1,
					delta_T, d_acumulador_1, pos_vol0, pos_vol1, cosPhi0);
			}
			else {
				procesarAristaVer_2s_waf_1step(h0m, h0, h1, h1p, q0x, q1x, H0m, H0, H1, H1p, normal,
					longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
					cosPhi0, hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
		else if ((! ultima_hebraX) && (threadIdx.x == 1)) {
			// Arista de comunicación derecha
			pos_vol0 = pos_y_hebra*num_volx + num_volx-1;
			pos_vol1 = -1;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = num_volx-1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			q0x = d_datosVolumenes_2[pos].x;

			ppv = num_volx;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			q1x = d_datosVolumenes_2[pos].x;

			ppv = num_volx-2;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = num_volx+1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaVer_2s_1step(h0, h1, q0x, longitud, area0, area1,
					delta_T, d_acumulador_1, pos_vol0, pos_vol1, cosPhi0);
			}
			else {
				procesarAristaVer_2s_waf_1step(h0m, h0, h1, h1p, q0x, q1x, H0m, H0, H1, H1p, normal,
					longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
					cosPhi0, hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
	}
}

// PASO 2

// Nota: esta función solo funciona bien para tipo=2. Si tipo=1, habría que evitar que escriba
// en posiciones del acumulador que se salen del cluster
__global__ void procesarAristasVerNivel0Paso2GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2,
				bool *d_refinarNivel0, double2 *d_correccionNivel0_2, double CFL, double epsilon_h, double hpos,
				double cvis, int tipo, int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0, front;
	TVec3 W0, W1, W0m, W1p, vaux;
	double H0m, H0, H1, H1p, aux;
	double cosPhi0;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	if ((pos_x_hebra <= num_volx) && (pos_y_hebra < num_voly)) {
		pos_vol0 = pos_y_hebra*num_volx + pos_x_hebra-1;
		pos_vol1 = pos_vol0 + 1;
		longitud = d_altoVolumenes[pos_y_hebra];
		datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
		area0 = datos_vol.x;
		cosPhi0 = datos_vol.y;
		area1 = area0;
		front = 0;
		normal = 1.0;

		ppv = pos_x_hebra-1;
		ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		if ((ppv < 0) && (id_hebraX == 0)) {
			// Condición de contorno
			W0.y *= borde1;
			pos_vol0 = pos_y_hebra*num_volx;
			pos_vol1 = -1;
			front = 1;
			normal = -1.0;
		}
		ppv = pos_x_hebra;
		ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		if ((ppv >= num_volx) && ultima_hebraX) {
			// Condición de contorno
			W1.y *= borde2;
			pos_vol0 = (pos_y_hebra+1)*num_volx - 1;
			pos_vol1 = -1; 
		}

		ppv = pos_x_hebra-2;
		ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0m.x = datos_vol.x;
		H0m = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0m.y = datos_vol.x;
		W0m.z = datos_vol.y;

		ppv = pos_x_hebra+1;
		ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
		pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1p.x = datos_vol.x;
		H1p = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1p.y = datos_vol.x;
		W1p.z = datos_vol.y;
        
		// Comprobamos si hay que aplicar corrección
		if ((numNiveles > 1) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel0[pos_vol0];
			refinar_vol1 = d_refinarNivel0[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_x_hebra < 2) && (id_hebraX == 0)) || ((pos_x_hebra > num_volx-2) && ultima_hebraX) || corregir) ? true : false);
		if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
			procesarAristaVer_2s_2step(&W0, &W1, H0, H1, d_acumulador_1, d_acumulador_2,
				pos_vol0, pos_vol1, CFL, cosPhi0, longitud, delta_T, area0, area1, cvis);
		}
		else {
			if (front == 1) {
				// Frontera izquierda.
				// Intercambiamos W0m por W1p, y W0 por W1
				v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
				v_copy3(&W0m, &vaux);  v_copy3(&W1p, &W0m);   v_copy3(&vaux, &W1p);
				aux = H0m; H0m = H1p; H1p = aux;
				aux = H0;  H0 = H1;   H1 = aux;
			}

			procesarAristaVer_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
				area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
				epsilon_h, cosPhi0, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
		}
		if ((corregir == 1) && (! flujos_cero))
			escribirCorreccionVol0DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol0, &Fmenos2, delta_T, area0);
		else if ((corregir == 2) && (! flujos_cero))
			escribirCorreccionVol1DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol1, &Fmas2, delta_T, area1);
	}
}

// tipo debe ser 1 (primer grupo de aristas verticales)
__global__ void procesarAristasVerParesNoComNivel0Paso2GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2,
				bool *d_refinarNivel0, double2 *d_correccionNivel0_2, double CFL, double epsilon_h, double hpos,
				double cvis, int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	TVec3 W0, W1, W0m, W1p, vaux;
	double H0m, H0, H1, H1p, aux;
	double cosPhi0;
	bool front_izq, front_der;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;

	if ((pos_x_hebra <= num_volx) && (pos_y_hebra < num_voly)) {
		front_izq = ( ((pos_x_hebra == 0) && (id_hebraX == 0)) ? true : false);
		front_der = ( ((pos_x_hebra >= num_volx) && ultima_hebraX) ? true : false);

		if (front_izq || front_der || ((pos_x_hebra > 0) && (pos_x_hebra < num_volx))) {
			pos_vol0 = pos_y_hebra*num_volx + pos_x_hebra-1;
			pos_vol1 = pos_vol0 + 1;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = pos_x_hebra-1;
			ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			if (front_izq) {
				// Condición de contorno
				W0.y *= borde1;
				pos_vol0 = pos_y_hebra*num_volx;
				pos_vol1 = -1;
				normal = -1.0;
			}
			ppv = pos_x_hebra;
			ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			if (front_der) {
				// Condición de contorno
				W1.y *= borde2;
				pos_vol0 = (pos_y_hebra+1)*num_volx - 1;
				pos_vol1 = -1; 
			}

			ppv = pos_x_hebra-2;
			ppv0 = ( ((ppv < 0) && (id_hebraX == 0)) ? 0 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = pos_x_hebra+1;
			ppv0 = ( ((ppv >= num_volx) && ultima_hebraX) ? num_volx-1 : ppv );
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;
        
			// Comprobamos si hay que aplicar corrección
			if ((numNiveles > 1) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel0[pos_vol0];
				refinar_vol1 = d_refinarNivel0[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_x_hebra < 2) && (id_hebraX == 0)) || ((pos_x_hebra > num_volx-2) && ultima_hebraX) || corregir) ? true : false);
			if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
				procesarAristaVer_2s_2step(&W0, &W1, H0, H1, d_acumulador_1, d_acumulador_2,
					pos_vol0, pos_vol1, CFL, cosPhi0, longitud, delta_T, area0, area1, cvis);
			}
			else {
				if (front_izq) {
					// Frontera izquierda.
					// Intercambiamos W0m por W1p, y W0 por W1
					v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
					v_copy3(&W0m, &vaux);  v_copy3(&W1p, &W0m);   v_copy3(&vaux, &W1p);
					aux = H0m; H0m = H1p; H1p = aux;
					aux = H0;  H0 = H1;   H1 = aux;
				}

				procesarAristaVer_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
					epsilon_h, cosPhi0, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
			}
			if ((corregir == 1) && (! flujos_cero))
				escribirCorreccionVol0DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol0, &Fmenos2, delta_T, area0);
			else if ((corregir == 2) && (! flujos_cero))
				escribirCorreccionVol1DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol1, &Fmas2, delta_T, area1);
		}
	}
}

// tipo debe ser 1 (primer grupo de aristas verticales)
__global__ void procesarAristasVerParesComNivel0Paso2GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2, double CFL, double epsilon_h,
				double hpos, double cvis, int id_hebraX, bool ultima_hebraX)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	int pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	TVec3 W0, W1, W0m, W1p;
	double H0m, H0, H1, H1p;
	double cosPhi0;

	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI_COM + threadIdx.y;
	// threadIdx.x es 0 o 1 (la anchura del bloque de hebras es 2)

	if (pos_y_hebra < num_voly) {
		if ((id_hebraX != 0) && (threadIdx.x == 0)) {
			// Arista de comunicación izquierda
			pos_vol0 = -1;
			pos_vol1 = pos_y_hebra*num_volx;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = -1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;

			ppv = 0;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;

			ppv = -2;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = 1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaVer_2s_2step(&W0, &W1, H0, H1, d_acumulador_1, d_acumulador_2,
					pos_vol0, pos_vol1, CFL, cosPhi0, longitud, delta_T, area0, area1, cvis);
			}
			else {
				procesarAristaVer_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
					epsilon_h, cosPhi0, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
		else if ((! ultima_hebraX) && (threadIdx.x == 1)) {
			// Arista de comunicación derecha
			pos_vol0 = pos_y_hebra*num_volx + num_volx-1;
			pos_vol1 = -1;
			longitud = d_altoVolumenes[pos_y_hebra];
			datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
			area0 = datos_vol.x;
			cosPhi0 = datos_vol.y;
			area1 = area0;
			normal = 1.0;

			ppv = num_volx-1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;

			ppv = num_volx;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;

			ppv = num_volx-2;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = num_volx+1;
			ppv0 = ppv;
			pos = (pos_y_hebra+2)*(num_volx+4) + ppv0+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaVer_2s_2step(&W0, &W1, H0, H1, d_acumulador_1, d_acumulador_2,
					pos_vol0, pos_vol1, CFL, cosPhi0, longitud, delta_T, area0, area1, cvis);
			}
			else {
				procesarAristaVer_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
					epsilon_h, cosPhi0, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
	}
}

/****************************/
/* Procesar aristas nivel 1 */
/****************************/

// PASO 1

__global__ void procesarAristasVerNivel1Paso1GPU(int l, int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int numVolxNivel0, int numVolxTotalNivel0, int inixNivel1,
				int iniyNivel1, int numVolxNivel1, int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1,
				double2 *d_acumulador_1, bool *d_refinarNivel0, bool *d_refinarNivel1, double *d_correccionEtaNivel0,
				double *d_correccionEtaNivel1, double CFL, double epsilon_h, double hpos, int ratio_ref, int inixSubmallaSupCluster,
				int iniySubmallaSupCluster, int inixSubmallaCluster, int iniySubmallaCluster, int tipo, bool ultima_hebraX_submalla)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1;
	double area1Nivel0;
	double longitud, cosPhi0;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	double H0m, H0, H1, H1p, aux;
	double h0m, h0, h1, h1p;
	double q0x, q1x;
	bool front_izq, front_der;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	if ((pos_x_hebra <= numVolxNivel1) && (pos_y_hebra < numVolyNivel1)) {
		front_izq = ( ((pos_x_hebra == 0) && (inixSubmallaCluster == 0)) ? true : false );
		front_der = ( ((pos_x_hebra == numVolxNivel1) && ultima_hebraX_submalla) ? true : false );

		pos_vol0 = pos_y_hebra*numVolxNivel1 + pos_x_hebra-1;
		pos_vol1 = pos_vol0 + 1;
		longitud = d_altoVolumenes[pos_y_hebra];
		datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
		area0 = datos_vol.x;
		cosPhi0 = datos_vol.y;
		area1 = area0;
		area1Nivel0 = area1*ratio_ref*ratio_ref;
		normal = 1.0;

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+1;
		datos_vol = d_datosVolumenes_1[pos];
		h0 = datos_vol.x;
		H0 = datos_vol.y;
		q0x = d_datosVolumenes_2[pos].x;
		if (front_izq) {
			// Borde izquierdo
			pos_vol0 = pos_y_hebra*numVolxNivel1;
			pos_vol1 = -1;
			normal = -1.0;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1 = datos_vol.x;
		H1 = datos_vol.y;
		q1x = d_datosVolumenes_2[pos].x;
		if (front_der) {
			// Frontera derecha
			pos_vol1 = -1;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra;
		datos_vol = d_datosVolumenes_1[pos];
		h0m = datos_vol.x;
		H0m = datos_vol.y;

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+3;
		datos_vol = d_datosVolumenes_1[pos];
		h1p = datos_vol.x;
		H1p = datos_vol.y;

		// Evitamos que escriba en posiciones del acumulador que se salen del cluster
		if ((pos_x_hebra == 0) && (inixSubmallaCluster != 0))
			pos_vol0 = -1;
		else if (pos_x_hebra == numVolxNivel1)
			pos_vol1 = -1;

		// Comprobamos si hay que aplicar corrección
		if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel1[pos_vol0];
			refinar_vol1 = d_refinarNivel1[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_x_hebra < 2) && (inixSubmallaCluster == 0)) || ((pos_x_hebra > numVolxNivel1-2) && ultima_hebraX_submalla) || corregir) ? true : false);
		if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
            procesarAristaVer_2s_1step(h0, h1, q0x, longitud, area0, area1, deltaTNivel1,
				d_acumulador_1, pos_vol0, pos_vol1, cosPhi0);
        }
        else {
            if (front_izq) {
                // Frontera izquierda.
                // Intercambiamos W0m por W1p, y W0 por W1
                aux = H0m; H0m = H1p; H1p = aux;
                aux = H0;  H0 = H1;   H1 = aux;
                aux = h0m; h0m = h1p; h1p = aux;
                aux = h0;  h0 = h1;   h1 = aux;
                aux = q0x; q0x = q1x; q1x = aux;
            }

            procesarAristaVer_2s_waf_1step(h0m, h0, h1, h1p, q0x, q1x, H0m, H0, H1, H1p, normal,
				longitud, area0, area1, deltaTNivel1, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
				cosPhi0, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
        }

		if (! flujos_cero) {
			// Corrección con respecto al nivel superior
			// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
			// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
			if (front_izq) {
				if (inixNivel1 > 0) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1-1)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso1(d_correccionEtaNivel0, pos_vol1_nivel0, Fmas, deltaTNivel1, area1Nivel0);
					}
				}
			}
			else if (front_der) {
				if (inixNivel1+pos_x_hebra < numVolxTotalNivel0*ratio_ref) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso1(d_correccionEtaNivel0, pos_vol1_nivel0, Fmas, deltaTNivel1, area1Nivel0);
					}
				}
			}
			// Corrección con respecto al nivel inferior
			if (corregir == 1)
				escribirCorreccionVol0DesdeNivel0Paso1(d_correccionEtaNivel1, pos_vol0, Fmenos, deltaTNivel1, area0);
			else if (corregir == 2)
				escribirCorreccionVol1DesdeNivel0Paso1(d_correccionEtaNivel1, pos_vol1, Fmas, deltaTNivel1, area1);
		}
	}
}

// PASO 2

__global__ void procesarAristasVerNivel1Paso2GPU(int l, int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_altoVolumenes, int numVolxNivel0, int numVolxTotalNivel0, int inixNivel1,
				int iniyNivel1, int numVolxNivel1, int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1, double2 *d_acumulador_1,
				double2 *d_acumulador_2, bool *d_refinarNivel0, bool *d_refinarNivel1, double2 *d_correccionNivel0_2,
				double2 *d_correccionNivel1_2, double CFL, double epsilon_h, double hpos, double cvis, int ratio_ref,
				int inixSubmallaSupCluster, int iniySubmallaSupCluster, int inixSubmallaCluster, int iniySubmallaCluster,
				int tipo, bool ultima_hebraX_submalla)
{
	double2 datos_vol;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1;
	double area1Nivel0;
	double longitud, cosPhi0;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	TVec3 W0, W1, W0m, W1p, vaux;
	double H0m, H0, H1, H1p, aux;
	bool front_izq, front_der;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	if ((pos_x_hebra <= numVolxNivel1) && (pos_y_hebra < numVolyNivel1)) {
		front_izq = ( ((pos_x_hebra == 0) && (inixSubmallaCluster == 0)) ? true : false );
		front_der = ( ((pos_x_hebra == numVolxNivel1) && ultima_hebraX_submalla) ? true : false );

		pos_vol0 = pos_y_hebra*numVolxNivel1 + pos_x_hebra-1;
		pos_vol1 = pos_vol0 + 1;
		longitud = d_altoVolumenes[pos_y_hebra];
		datos_vol = d_datosVolumenes_3[pos_y_hebra+1];
		area0 = datos_vol.x;
		cosPhi0 = datos_vol.y;
		area1 = area0;
		area1Nivel0 = area1*ratio_ref*ratio_ref;
		normal = 1.0;

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+1;
		datos_vol = d_datosVolumenes_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		if (front_izq) {
			// Borde izquierdo
			pos_vol0 = pos_y_hebra*numVolxNivel1;
			pos_vol1 = -1;
			normal = -1.0;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		if (front_der) {
			// Frontera derecha
			pos_vol1 = -1;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra;
		datos_vol = d_datosVolumenes_1[pos];
		W0m.x = datos_vol.x;
		H0m = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0m.y = datos_vol.x;
		W0m.z = datos_vol.y;

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+3;
		datos_vol = d_datosVolumenes_1[pos];
		W1p.x = datos_vol.x;
		H1p = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1p.y = datos_vol.x;
		W1p.z = datos_vol.y;

		// Evitamos que escriba en posiciones del acumulador que se salen del cluster
		if ((pos_x_hebra == 0) && (inixSubmallaCluster != 0))
			pos_vol0 = -1;
		else if (pos_x_hebra == numVolxNivel1)
			pos_vol1 = -1;

		// Comprobamos si hay que aplicar corrección
		if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel1[pos_vol0];
			refinar_vol1 = d_refinarNivel1[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_x_hebra < 2) && (inixSubmallaCluster == 0)) || ((pos_x_hebra > numVolxNivel1-2) && ultima_hebraX_submalla) || corregir) ? true : false);
		if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
            procesarAristaVer_2s_2step(&W0, &W1, H0, H1, d_acumulador_1, d_acumulador_2,
				pos_vol0, pos_vol1, CFL, cosPhi0, longitud, deltaTNivel1, area0, area1, cvis);
        }
        else {
            if (front_izq) {
                // Frontera izquierda.
                // Intercambiamos W0m por W1p, y W0 por W1
                v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
                v_copy3(&W0m, &vaux);  v_copy3(&W1p, &W0m);   v_copy3(&vaux, &W1p);
                aux = H0m; H0m = H1p; H1p = aux;
                aux = H0;  H0 = H1;   H1 = aux;
            }

            procesarAristaVer_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
				area0, area1, deltaTNivel1, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
				epsilon_h, cosPhi0, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
        }

		if (! flujos_cero) {
			// Corrección con respecto al nivel superior
			// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
			// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
			if (front_izq) {
				if (inixNivel1 > 0) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1-1)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso2(d_correccionNivel0_2, pos_vol1_nivel0, &Fmas2, deltaTNivel1, area1Nivel0);
					}
				}
			}
			else if (front_der) {
				if (inixNivel1+pos_x_hebra < numVolxTotalNivel0*ratio_ref) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso2(d_correccionNivel0_2, pos_vol1_nivel0, &Fmas2, deltaTNivel1, area1Nivel0);
					}
				}
			}
			// Corrección con respecto al nivel inferior
			if (corregir == 1)
				escribirCorreccionVol0DesdeNivel0Paso2(d_correccionNivel1_2, pos_vol0, &Fmenos2, deltaTNivel1, area0);
			else if (corregir == 2)
				escribirCorreccionVol1DesdeNivel0Paso2(d_correccionNivel1_2, pos_vol1, &Fmas2, deltaTNivel1, area1);
		}
	}
}

#endif
