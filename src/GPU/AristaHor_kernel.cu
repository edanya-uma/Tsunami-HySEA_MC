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

#ifndef _ARISTAHOR_KERNEL_H_
#define _ARISTAHOR_KERNEL_H_

#include "AristaCommon.cu"

__device__ void procesarAristaHor_2s_1step(double h0, double h1, double q0y, double longitud, double area0, double area1,
				double delta_T, double2 *d_acumulador_1, int pos_vol0, int pos_vol1, double cosPhi0, double cosPhi1)
{
	double Fmenos;

	Fmenos = longitud*q0y*cosPhi0;
	positividad_H(h0, h1, cosPhi0, cosPhi1, delta_T, area0, area1, &Fmenos);

	if (pos_vol0 >= 0)
		d_acumulador_1[pos_vol0].x -= Fmenos/cosPhi0;
	d_acumulador_1[pos_vol1].x += Fmenos/cosPhi1;
}

__device__ void procesarAristaHor_2s_waf_1step(double h0m, double h0, double h1, double h1p, double q0y, double q1y,
				double H0m, double H0, double H1, double H1p, double normal, double longitud, double area0, double area1,
				double delta_T, double2 *d_acumulador_1, int pos_vol0, int pos_vol1, double epsilon_h, double cosPhi0,
				double cosPhi1, double hpos, bool alfa_cero, double *Fmas2s, double *Fmenos2s, bool *flujos_cero)
{
	double Fmenoswaf;
	double hij, uijn;
	double fl0, fl1;
	double q0n, q1n;
	double a0, c0, maxheps;
	double aut1, aut2, max_autovalor;
	double h0rg, h1rg;
	double u0n, u1n;
	double sqrt_h0, sqrt_h1, deta, Hm;
	double eta0m, eta0, eta1, eta1p;
	double alr, blr;
	double sgL, sgR;
	double xiL, xiR;
	double val, alfa;

	if ((h0 > EPSILON) || (h1 > EPSILON)) {
		*flujos_cero = false;
		q0n = q0y*normal;
		q1n = q1y*normal;
		hij = 0.5*(h0 + h1);
		c0 = sqrt(hij);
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

		*Fmenos2s = longitud*q0n*cosPhi0*normal;

		sqrt_h0 = sqrt(h0);
		sqrt_h1 = sqrt(h1);
		uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);

		val = (2.0*longitud*delta_T) / (area0 + area1);
		aut1 = min(uijn-c0, u0n - sqrt_h0);
		aut2 = max(uijn+c0, u1n + sqrt_h1);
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
		fl1 = q1n*cosPhi1;
		fl0 = q0n*cosPhi0;

		Hm = min(H0,H1);
		deta = 0.5*(cosPhi0+cosPhi1)*(max(eta1+Hm, 0.0) - max(eta0+Hm, 0.0)) - uijn*uijn*(cosPhi1-cosPhi0);
		Fmenoswaf = 0.5*(fl0+fl1-a0*deta)*longitud;

		if (alfa_cero)
			alfa = 0.0;
		else
			alfa = (1.0/(1.0 + exp(-15.0*(1.0 - 0.5*hpos/(hij+EPSILON)))))*(hij < hpos) + 1.0*(hij >= hpos);

		*Fmenos2s = alfa*(*Fmenos2s) + (1.0-alfa)*Fmenoswaf;
		positividad_H(h0, h1, cosPhi0, cosPhi1, delta_T, area0, area1, Fmenos2s);
		*Fmas2s = -(*Fmenos2s);

		if (pos_vol0 >= 0)
			d_acumulador_1[pos_vol0].x -= (*Fmenos2s)/cosPhi0;
		if (pos_vol1 != -1)
			d_acumulador_1[pos_vol1].x += (*Fmenos2s)/cosPhi1;
	}
	else {
		*flujos_cero = true;
	}
}

__device__ void procesarAristaHor_2s_2step(TVec3 *W0, TVec3 *W1, double H0, double H1, double longitud,
				double area0, double area1, double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2,
				int pos_vol0, int pos_vol1, double CFL, double epsilon_h, double cosPhi0, double cosPhi1,
				double cvis, double hpos)
{
	TVec2 Fmenos2s, Fmas2s;
	double2 acum;
	double a0;
	double hij, Hm, u0n, u1n;
	double sqrt_h0, sqrt_h1, uijn;
	double max_autovalor, deta, c0;
	double val, cd, DES;
	double icos0 = 1.0/cosPhi0;
	double icos1 = 1.0/cosPhi1;

	hij = 0.5*(W0->x + W1->x);
	Hm = min(H0,H1);
	u0n = W0->z/W0->x;
	u1n = W1->z/W1->x;
	sqrt_h0 = sqrt(W0->x);
	sqrt_h1 = sqrt(W1->x);
	uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);
	c0 = sqrt(hij);
	max_autovalor = fabs(uijn) + c0;
	deta = 0.5*(cosPhi0+cosPhi1)*(max(W1->x-H1+Hm, 0.0) - max(W0->x-H0+Hm, 0.0)) - uijn*uijn*(cosPhi1-cosPhi0);

	if (uijn < 0.0) {
		Fmenos2s.y = u1n*W1->z*longitud;
		Fmas2s.y = -Fmenos2s.y;
		Fmenos2s.y *= cosPhi1*icos0;
		Fmenos2s.y += hij*deta*longitud*icos0;
		Fmenos2s.x = u1n*W1->y*longitud;
		Fmas2s.x = -Fmenos2s.x;
	}
	else {
		Fmenos2s.y = u0n*W0->z*longitud;
		Fmas2s.y = -Fmenos2s.y*cosPhi0*icos1;
		Fmenos2s.y += hij*deta*longitud*icos0;
		Fmenos2s.x = u0n*W0->y*longitud;
		Fmas2s.x = -Fmenos2s.x;
	}

/*	dtloc=CFL*(area0+area1)/(2.0*longitud*c0);
	dtloc=min(dtloc,delta_T);
	val = (2.0*longitud*delta_T) / (area0 + area1);
	cd=0.5*(1.0-cvis/(1.0+exp(-20.0*(1.0-hpos/h1ij))))*delta_T/dtloc;*/

	val = (2.0*longitud*delta_T) / (area0 + area1);
	cd = 0.5*(1.0-cvis);

	DES = cd*val*max_autovalor*max_autovalor*(W1->z*cosPhi1-W0->z*cosPhi0)*longitud;
	Fmenos2s.y -= DES*icos0;
	Fmas2s.y += DES*icos1;

	a0 = longitud*max_autovalor;
	if (pos_vol0 >= 0) {
		d_acumulador_1[pos_vol0].y += a0;
		acum = d_acumulador_2[pos_vol0];
		acum.x -= Fmenos2s.x;
		acum.y -= Fmenos2s.y;
		d_acumulador_2[pos_vol0] = acum;
	}

	d_acumulador_1[pos_vol1].y += a0;
	acum = d_acumulador_2[pos_vol1];
	acum.x -= Fmas2s.x;
	acum.y -= Fmas2s.y;
	d_acumulador_2[pos_vol1] = acum;
}

__device__ void procesarAristaHor_2s_waf_2step(TVec3 *W0m, TVec3 *W0, TVec3 *W1, TVec3 *W1p, double H0m, double H0,
				double H1, double H1p, double normal, double longitud, double area0, double area1, double delta_T,
				double2 *d_acumulador_1, double2 *d_acumulador_2, int pos_vol0, int pos_vol1, double CFL,
				double epsilon_h, double cosPhi0, double cosPhi1, double cvis, double hpos, bool alfa_cero,
				TVec2 *Fmas2, TVec2 *Fmenos2, bool *flujos_cero)
{
	TVec2 DES;
	TVec3 Fmas3, Fmenos3;
	TVec3 Fmas2s, Fmenos2s;
	TVec2 fl0, fl1;
	double2 acum;
	double hij, uijn, uijt;
	double a0, a1, c0, maxheps;
	double aut1, aut2, max_autovalor;
	double h0rg, h1rg;
	double u0n, u1n;
	double q0mt, q0t, q1t, q1pt;
	double h0m, h0, h1, h1p;
	double sqrt_h0, sqrt_h1, deta, dq, Hm;
	TVec2 W0_rot, W1_rot;
	double p0m, p0, p1, p1p;
	double alr, blr;
	double sgL, sgR;
	double xiL, xiR;
	double val, aux;
	double cd, alfa, des;
	double icos0, icos1;
    
    if ((W0->x >EPSILON) || (W1->x > EPSILON)) {
		*flujos_cero = false;
        icos0 = 1.0/cosPhi0;
        icos1 = 1.0/cosPhi1;
        W0_rot.x = W0->x;
        W0_rot.y = W0->z*normal;
        W1_rot.x = W1->x;
        W1_rot.y = W1->z*normal;
        h0 = W0_rot.x;
        h1 = W1_rot.x;
        hij = 0.5*(h0 + h1);
        c0 = sqrt(hij);

        p0m = W0m->x - H0m;
        p0  = W0->x - H0;
        p1  = W1->x - H1;
        p1p = W1p->x - H1p;
        tratamientoSecoMojado(h0, h1, p0, p1, H0, H1, epsilon_h, &(W0_rot.y), &(W1_rot.y));

        maxheps = max(h0,epsilon_h);
        h0rg = M_SQRT2*h0 / sqrt(h0*h0*h0*h0 + maxheps*maxheps*maxheps*maxheps);
        u0n = h0rg*W0_rot.y;
        maxheps = max(h1,epsilon_h);
        h1rg = M_SQRT2*h1 / sqrt(h1*h1*h1*h1 + maxheps*maxheps*maxheps*maxheps);
        u1n = h1rg*W1_rot.y;
        sqrt_h0 = sqrt(h0);
        sqrt_h1 = sqrt(h1);
        uijn = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);
        val = (2.0*longitud*delta_T) / (area0 + area1);
        aut1 = min(uijn-c0, u0n - sqrt_h0);
        aut2 = max(uijn+c0, u1n + sqrt_h1);
        max_autovalor = max(fabs(aut2), fabs(aut1));

        Hm = min(H0,H1);
        deta = 0.5*(cosPhi0+cosPhi1)*(max(p1+Hm, 0.0) - max(p0+Hm, 0.0)) - uijn*uijn*(cosPhi1-cosPhi0);
        
        if (uijn < 0.0) {
            Fmenos2s.z = u1n*W1_rot.y*longitud*normal;
            Fmas2s.z = -Fmenos2s.z;
            Fmenos2s.z *= cosPhi1*icos0;
            Fmenos2s.z += hij*deta*longitud*icos0;
            Fmenos2s.y = u1n*W1->y*longitud;
            Fmas2s.y = -Fmenos2s.y;
        }
        else {
            Fmenos2s.z = u0n*W0_rot.y*longitud*normal;
            Fmas2s.z = -Fmenos2s.z*cosPhi0*icos1;
            Fmenos2s.z += hij*deta*longitud*icos0;
            Fmenos2s.y = u0n*W0->y*longitud;
            Fmas2s.y = -Fmenos2s.y;
        }

/*      dtloc=CFL*(area0+area1)/(2.0*longitud*c0);
        dtloc=min(dtloc,delta_T);
        cd=0.5*(1.0-cvis/(1.0+exp(-20.0*(1.0-hpos/h1ij))))*delta_T/dtloc;*/
        cd = 0.5*(1.0 - cvis/(1.0 + exp(-20.0*(1.0-hpos/hij))));

        fl1.x = W1_rot.y*cosPhi1;
        fl1.y = u1n*fl1.x;
        fl0.x = W0_rot.y*cosPhi0;
        fl0.y = u0n*fl0.x;
        dq = fl1.x-fl0.x;

        des = cd*val*max_autovalor*max_autovalor*dq*longitud;
        Fmenos2s.z -= des*icos0;
        Fmas2s.z += des*icos1;

        if (alfa_cero)
            xiL = xiR = 0.0;
        else {
            xiL = limitador_monotono(p0m,p0,p1,p1p,aut1);
            xiR = limitador_monotono(p0m,p0,p1,p1p,aut2);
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
        Fmenos2->x *= longitud;
        Fmenos2->y *= longitud;
        Fmas2->x *= longitud;
        Fmas2->y *= longitud;

        h0m = W0m->x;
        h1p = W1p->x;
        q0mt = -W0m->y*normal;
        q0t = -W0->y*normal;
        q1t = -W1->y*normal;
        q1pt = -W1p->y*normal;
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
        uijt = 0.5*(u0n*icos0 + u1n*icos1) - 0.5*((1.0-xiL)*a0 + xiL*uijn*val)*(u1n*icos1 - u0n*icos0);
        aux = Fmenos2->x*uijt;
        Fmas3.y = aux*normal;
        Fmas3.z = Fmas2->y*normal*icos1;
        Fmenos3.y = -aux*normal;
        Fmenos3.z = Fmenos2->y*normal*icos0;

        if (max_autovalor < epsilon_h)
            max_autovalor += epsilon_h;

		if (alfa_cero)
			alfa = 0.0;
		else
			alfa = (1.0/(1.0 + exp(-15.0*(1.0 - 0.5*hpos/(hij+EPSILON)))))*(hij < hpos) + 1.0*(hij >= hpos);

		Fmenos2->x = alfa*Fmenos2s.y + (1.0-alfa)*Fmenos3.y;
		Fmenos2->y = alfa*Fmenos2s.z + (1.0-alfa)*Fmenos3.z;

		Fmas2->x = alfa*Fmas2s.y + (1.0-alfa)*Fmas3.y;
		Fmas2->y = alfa*Fmas2s.z + (1.0-alfa)*Fmas3.z;

		a0 = longitud*max_autovalor;
		if (pos_vol0 >= 0) {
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

__global__ void procesarAristasHorNivel0Paso1GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, bool *d_refinarNivel0,
				double *d_correccionEtaNivel0, double CFL, double epsilon_h, double hpos, int tipo,
				int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0, front;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y, aux;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra <= num_voly)) {
		pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
		pos_vol1 = pos_vol0 + num_volx;
		longitud = d_anchoVolumenes[pos_y_hebra];
		front = 0;
		normal = 1.0;

		ppv = pos_y_hebra-1;
		ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0 = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		q0y = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0+1];
		area0 = datos_vol2.x;
		cosPhi0 = datos_vol2.y;
		if ((ppv < 0) && (id_hebraY == 0)) {
			q0y *= borde1;
			pos_vol0 = pos_x_hebra;
			pos_vol1 = -1;
			front = 1;
			normal = -1.0;
		}
		ppv = pos_y_hebra;
		ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1 = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		q1y = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0+1];
		area1 = datos_vol2.x;
		cosPhi1 = datos_vol2.y;
		if ((ppv >= num_voly) && ultima_hebraY) {
			// Condición de contorno
			q1y *= borde2;
			pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
			pos_vol1 = -1;
		}

		ppv = pos_y_hebra-2;
		ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0m = datos_vol.x;
		H0m = datos_vol.y;

		ppv = pos_y_hebra+1;
		ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1p = datos_vol.x;
		H1p = datos_vol.y;

		// Comprobamos si hay que aplicar corrección
		if ((numNiveles > 1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel0[pos_vol0];
			refinar_vol1 = d_refinarNivel0[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_y_hebra < 2) && (id_hebraY == 0)) || ((pos_y_hebra > num_voly-2) && ultima_hebraY) || corregir) ? true : false);
		if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
			procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, delta_T,
				d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
		}
		else {
			if (front == 1) {
				aux = H0m; H0m = H1p; H1p = aux;
				aux = H0;  H0 = H1;   H1 = aux;
				aux = h0m; h0m = h1p; h1p = aux;
				aux = h0;  h0 = h1;   h1 = aux;
				aux = q0y;  q0y = q1y;   q1y = aux;
				aux = area0; area0 = area1; area1 = aux;
				aux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = aux;
			}

			procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal,
				longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
				cosPhi0, cosPhi1, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
		}
		if ((corregir == 1) && (! flujos_cero))
			escribirCorreccionVol0DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol0, Fmenos, delta_T, area0);
		else if ((corregir == 2) && (! flujos_cero))
			escribirCorreccionVol1DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol1, Fmas, delta_T, area1);
	}
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesNoComNivel0Paso1GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, bool *d_refinarNivel0,
				double *d_correccionEtaNivel0, double CFL, double epsilon_h, double hpos, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y, aux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);

	if ((pos_x_hebra < num_volx) && (pos_y_hebra <= num_voly)) {
		front_sup = ( ((pos_y_hebra == 0) && (id_hebraY == 0)) ? true : false);
		front_inf = ( ((pos_y_hebra >= num_voly) && ultima_hebraY) ? true : false);

		if (front_sup || front_inf || ((pos_y_hebra > 0) && (pos_y_hebra < num_voly))) {
			pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
			pos_vol1 = pos_vol0 + num_volx;
			longitud = d_anchoVolumenes[pos_y_hebra];
			normal = 1.0;

			ppv = pos_y_hebra-1;
			ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q0y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;
			if (front_sup) {
				q0y *= borde1;
				pos_vol0 = pos_x_hebra;
				pos_vol1 = -1;
				normal = -1.0;
			}
			ppv = pos_y_hebra;
			ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q1y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;
			if (front_inf) {
				// Condición de contorno
				q1y *= borde2;
				pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
				pos_vol1 = -1;
			}

			ppv = pos_y_hebra-2;
			ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = pos_y_hebra+1;
			ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			// Comprobamos si hay que aplicar corrección
			if ((numNiveles > 1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel0[pos_vol0];
				refinar_vol1 = d_refinarNivel0[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_y_hebra < 2) && (id_hebraY == 0)) || ((pos_y_hebra > num_voly-2) && ultima_hebraY) || corregir) ? true : false);
			if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, delta_T,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				if (front_sup) {
					aux = H0m; H0m = H1p; H1p = aux;
					aux = H0;  H0 = H1;   H1 = aux;
					aux = h0m; h0m = h1p; h1p = aux;
					aux = h0;  h0 = h1;   h1 = aux;
					aux = q0y;  q0y = q1y;   q1y = aux;
					aux = area0; area0 = area1; area1 = aux;
					aux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = aux;
				}

				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal,
					longitud, area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
					cosPhi0, cosPhi1, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
			}
			if ((corregir == 1) && (! flujos_cero))
				escribirCorreccionVol0DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol0, Fmenos, delta_T, area0);
			else if ((corregir == 2) && (! flujos_cero))
				escribirCorreccionVol1DesdeNivel0Paso1(d_correccionEtaNivel0, pos_vol1, Fmas, delta_T, area1);
		}
	}
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesComNivel0Paso1GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double delta_T, double2 *d_acumulador_1, double CFL, double epsilon_h, double hpos, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI_COM + threadIdx.x;
	// threadIdx.y es 0 o 1 (la altura del bloque de hebras es 2)

	if (pos_x_hebra < num_volx) {
		if ((id_hebraY != 0) && (threadIdx.y == 0)) {
			// Arista de comunicación superior.
			pos_vol0 = -num_volx + pos_x_hebra;
			pos_vol1 = pos_x_hebra;
			longitud = d_anchoVolumenes[threadIdx.y];
			normal = 1.0;

			ppv = -1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q0y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = 0;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q1y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = -2;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = 1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, delta_T,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0, cosPhi1,
					hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
		else if ((! ultima_hebraY) && (threadIdx.y == 1)) {
			// Arista de comunicación inferior
			pos_vol0 = (num_voly-1)*num_volx + pos_x_hebra;
			pos_vol1 = pos_vol0 + num_volx;
			longitud = d_anchoVolumenes[num_voly];
			normal = 1.0;

			ppv = num_voly-1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q0y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = num_voly;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q1y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = num_voly-2;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = num_voly+1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, delta_T,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0, cosPhi1,
					hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
	}
}

// PASO 2

__global__ void procesarAristasHorNivel0Paso2GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2,
				bool *d_refinarNivel0, double2 *d_correccionNivel0_2, double CFL, double epsilon_h, double hpos,
				double cvis, int tipo, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0, front;
	TVec3 W0m, W0, W1, W1p, vaux;
	double H0m, H0, H1, H1p, Haux;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra <= num_voly)) {
		pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
		pos_vol1 = pos_vol0 + num_volx;
		longitud = d_anchoVolumenes[pos_y_hebra];
		front = 0;
		normal = 1.0;

		ppv = pos_y_hebra-1;
		ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0+1];
		area0 = datos_vol2.x;
		cosPhi0 = datos_vol2.y;
		if ((ppv < 0) && (id_hebraY == 0)) {
			W0.z *= borde1;
			pos_vol0 = pos_x_hebra;
			pos_vol1 = -1;
			front = 1;
			normal = -1.0;
		}
		
		ppv = pos_y_hebra;
		ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0+1];
		area1 = datos_vol2.x;
		cosPhi1 = datos_vol2.y;
		if ((ppv >= num_voly) && ultima_hebraY) {
			// Condición de contorno
			W1.z *= borde2;
			pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
			pos_vol1 = -1;
		}

		ppv = pos_y_hebra-2;
		ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0m.x = datos_vol.x;
		H0m = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0m.y = datos_vol.x;
		W0m.z = datos_vol.y;
            
		ppv = pos_y_hebra+1;
		ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
		pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1p.x = datos_vol.x;
		H1p = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1p.y = datos_vol.x;
		W1p.z = datos_vol.y;

		// Comprobamos si hay que aplicar corrección
		if ((numNiveles > 1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel0[pos_vol0];
			refinar_vol1 = d_refinarNivel0[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_y_hebra < 2) && (id_hebraY == 0)) || ((pos_y_hebra > num_voly-2) && ultima_hebraY) || corregir) ? true : false);
		if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
			procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, delta_T, d_acumulador_1,
				d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
		}
		else {
			if (front == 1) {
				// Frontera superior.
				// Intercambiamos W0m por W1p, y W0 por W1
				v_copy3(&W0m, &vaux); v_copy3(&W1p, &W0m); v_copy3(&vaux, &W1p);
				v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
				Haux = H0m; H0m = H1p; H1p = Haux;
				Haux = H0;  H0 = H1;   H1 = Haux;
				Haux = area0; area0 = area1; area1 = Haux;
				Haux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = Haux;
			}

			procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
				area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
				cosPhi0, cosPhi1, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
		}
		if ((corregir == 1) && (! flujos_cero))
			escribirCorreccionVol0DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol0, &Fmenos2, delta_T, area0);
		else if ((corregir == 2) && (! flujos_cero))
			escribirCorreccionVol1DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol1, &Fmas2, delta_T, area1);
	}
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesNoComNivel0Paso2GPU(int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double borde1, double borde2, double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2,
				bool *d_refinarNivel0, double2 *d_correccionNivel0_2, double CFL, double epsilon_h, double hpos,
				double cvis, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	TVec3 W0m, W0, W1, W1p, vaux;
	double H0m, H0, H1, H1p, Haux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);

	if ((pos_x_hebra < num_volx) && (pos_y_hebra <= num_voly)) {
		front_sup = ( ((pos_y_hebra == 0) && (id_hebraY == 0)) ? true : false);
		front_inf = ( ((pos_y_hebra >= num_voly) && ultima_hebraY) ? true : false);

		if (front_sup || front_inf || ((pos_y_hebra > 0) && (pos_y_hebra < num_voly))) {
			pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
			pos_vol1 = pos_vol0 + num_volx;
			longitud = d_anchoVolumenes[pos_y_hebra];
			normal = 1.0;

			ppv = pos_y_hebra-1;
			ppv0 = (front_sup ? 0 : ppv);
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;
			if (front_sup) {
				W0.z *= borde1;
				pos_vol0 = pos_x_hebra;
				pos_vol1 = -1;
				normal = -1.0;
			}
		
			ppv = pos_y_hebra;
			ppv0 = (front_inf ? num_voly-1 : ppv);
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;
			if (front_inf) {
				// Condición de contorno
				W1.z *= borde2;
				pos_vol0 = (pos_y_hebra-1)*num_volx + pos_x_hebra;
				pos_vol1 = -1;
			}

			ppv = pos_y_hebra-2;
			ppv0 = ( ((ppv < 0) && (id_hebraY == 0)) ? 0 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = pos_y_hebra+1;
			ppv0 = ( ((ppv >= num_voly) && ultima_hebraY) ? num_voly-1 : ppv );
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			// Comprobamos si hay que aplicar corrección
			if ((numNiveles > 1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel0[pos_vol0];
				refinar_vol1 = d_refinarNivel0[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_y_hebra < 2) && (id_hebraY == 0)) || ((pos_y_hebra > num_voly-2) && ultima_hebraY) || corregir) ? true : false);
			if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, delta_T, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				if (front_sup) {
					// Frontera superior.
					// Intercambiamos W0m por W1p, y W0 por W1
					v_copy3(&W0m, &vaux); v_copy3(&W1p, &W0m); v_copy3(&vaux, &W1p);
					v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
					Haux = H0m; H0m = H1p; H1p = Haux;
					Haux = H0;  H0 = H1;   H1 = Haux;
					Haux = area0; area0 = area1; area1 = Haux;
					Haux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = Haux;
				}

				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
					cosPhi0, cosPhi1, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
			}
			if ((corregir == 1) && (! flujos_cero))
				escribirCorreccionVol0DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol0, &Fmenos2, delta_T, area0);
			else if ((corregir == 2) && (! flujos_cero))
				escribirCorreccionVol1DesdeNivel0Paso2(d_correccionNivel0_2, pos_vol1, &Fmas2, delta_T, area1);
		}
	}
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesComNivel0Paso2GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int num_volx, int num_voly, int numVolxTotalNivel0,
				double delta_T, double2 *d_acumulador_1, double2 *d_acumulador_2, double CFL, double epsilon_h,
				double hpos, double cvis, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	TVec3 W0m, W0, W1, W1p;
	double H0m, H0, H1, H1p;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI_COM + threadIdx.x;
	// threadIdx.y es 0 o 1 (la altura del bloque de hebras es 2)

	if (pos_x_hebra < num_volx) {
		if ((id_hebraY != 0) && (threadIdx.y == 0)) {
			// Arista de comunicación superior.
			pos_vol0 = -num_volx + pos_x_hebra;
			pos_vol1 = pos_x_hebra;
			longitud = d_anchoVolumenes[threadIdx.y];
			normal = 1.0;

			ppv = threadIdx.y-1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = threadIdx.y;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = threadIdx.y-2;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = threadIdx.y+1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, delta_T, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
					cosPhi0, cosPhi1, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
		else if ((! ultima_hebraY) && (threadIdx.y == 1)) {
			// Arista de comunicación inferior
			pos_vol0 = (num_voly-1)*num_volx + pos_x_hebra;
			pos_vol1 = pos_vol0 + num_volx;
			longitud = d_anchoVolumenes[num_voly];
			normal = 1.0;

			ppv = num_voly-1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = num_voly;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = num_voly-2;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = num_voly+1;
			ppv0 = ppv;
			pos = (ppv0+2)*(num_volx+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, delta_T, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, delta_T, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
					cosPhi0, cosPhi1, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
	}
}

/****************************/
/* Procesar aristas nivel 1 */
/****************************/

// PASO 1

__global__ void procesarAristasHorNivel1Paso1GPU(int l, int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel0, int numVolxTotalNivel0, int numVolyTotalNivel0,
				int inixNivel1, int iniyNivel1, int numVolxNivel1, int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1,
				double2 *d_acumulador_1, bool *d_refinarNivel0, bool *d_refinarNivel1, double *d_correccionEtaNivel0,
				double *d_correccionEtaNivel1, double CFL, double epsilon_h, double hpos, int ratio_ref, int inixSubmallaSupCluster,
				int iniySubmallaSupCluster, int inixSubmallaCluster, int iniySubmallaCluster, int tipo, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double area1Nivel0, normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	int ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y, aux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < numVolxNivel1) && (pos_y_hebra <= numVolyNivel1)) {
		front_sup = ( ((pos_y_hebra == 0) && (iniySubmallaCluster == 0)) ? true : false );
		front_inf = ( ((pos_y_hebra == numVolyNivel1) && ultima_hebraY_submalla) ? true : false );

		pos_vol0 = (pos_y_hebra-1)*numVolxNivel1 + pos_x_hebra;
		pos_vol1 = pos_vol0 + numVolxNivel1;
		longitud = d_anchoVolumenes[pos_y_hebra];
		normal = 1.0;

		ppv0 = (front_sup ? 1 : pos_y_hebra);
		pos = (pos_y_hebra+1)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0 = datos_vol.x;
		H0 = datos_vol.y;
		q0y = d_datosVolumenes_2[pos].y;
		datos_vol2 = d_datosVolumenes_3[ppv0];
		area0 = datos_vol2.x;
		cosPhi0 = datos_vol2.y;
		if (front_sup) {
			// Frontera superior
			pos_vol0 = pos_x_hebra;
			pos_vol1 = -1;
			normal = -1.0;
		}

		ppv0 = (front_inf ? numVolyNivel1 : pos_y_hebra+1);
		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1 = datos_vol.x;
		H1 = datos_vol.y;
		q1y = d_datosVolumenes_2[pos].y;
		datos_vol2 = d_datosVolumenes_3[ppv0];
		area1 = datos_vol2.x;
		cosPhi1 = datos_vol2.y;
		area1Nivel0 = area1*ratio_ref*ratio_ref;
		if (front_inf) {
			// Frontera inferior
			pos_vol1 = -1;
		}

		pos = pos_y_hebra*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h0m = datos_vol.x;
		H0m = datos_vol.y;

		pos = (pos_y_hebra+3)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		h1p = datos_vol.x;
		H1p = datos_vol.y;

		// Comprobamos si hay que aplicar corrección
		if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel1[pos_vol0];
			refinar_vol1 = d_refinarNivel1[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_y_hebra < 2) && (iniySubmallaCluster == 0)) || ((pos_y_hebra > numVolyNivel1-2) && ultima_hebraY_submalla) || corregir) ? true : false);
		if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
			procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, deltaTNivel1,
				d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
		}
		else {
			if (front_sup) {
				aux = H0m; H0m = H1p; H1p = aux;
				aux = H0;  H0 = H1;   H1 = aux;
				aux = h0m; h0m = h1p; h1p = aux;
				aux = h0;  h0 = h1;   h1 = aux;
				aux = q0y;  q0y = q1y;   q1y = aux;
				aux = area0; area0 = area1; area1 = aux;
				aux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = aux;
			}

			procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal,
				longitud, area0, area1, deltaTNivel1, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
				cosPhi0, cosPhi1, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
		}

		if (! flujos_cero) {
			// Corrección con respecto al nivel superior
			// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
			// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
			if (front_sup) {
				if (iniyNivel1 > 0) {
					pos = iniyNivel1-1;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso1(d_correccionEtaNivel0, pos_vol1_nivel0, Fmas, deltaTNivel1, area1Nivel0);
					}
				}
			}
			else if (front_inf) {
				pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
				if (pos < numVolyTotalNivel0*ratio_ref) {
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

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesNoComNivel1Paso1GPU(int l, int numNiveles, double2 *d_datosVolumenes_1,
				double2 *d_datosVolumenes_2, double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel0,
				int numVolxTotalNivel0, int numVolyTotalNivel0, int inixNivel1, int iniyNivel1, int numVolxNivel1,
				int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1, double2 *d_acumulador_1, bool *d_refinarNivel0,
				bool *d_refinarNivel1, double *d_correccionEtaNivel0, double *d_correccionEtaNivel1, double CFL,
				double epsilon_h, double hpos, int ratio_ref, int inixSubmallaSupCluster, int iniySubmallaSupCluster,
				int inixSubmallaCluster, int iniySubmallaCluster, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double area1Nivel0, normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	int ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y, aux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);

	if ((pos_x_hebra < numVolxNivel1) && (pos_y_hebra <= numVolyNivel1)) {
		front_sup = ( ((pos_y_hebra == 0) && (iniySubmallaCluster == 0)) ? true : false);
		front_inf = ( ((pos_y_hebra == numVolyNivel1) && ultima_hebraY_submalla) ? true : false);

		if (front_sup || front_inf || ((pos_y_hebra > 0) && (pos_y_hebra < numVolyNivel1))) {
			pos_vol0 = (pos_y_hebra-1)*numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_vol0 + numVolxNivel1;
			longitud = d_anchoVolumenes[pos_y_hebra];
			normal = 1.0;

			ppv0 = (front_sup ? 1 : pos_y_hebra);
			pos = (pos_y_hebra+1)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			q0y = d_datosVolumenes_2[pos].y;
			datos_vol2 = d_datosVolumenes_3[ppv0];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;
			if (front_sup) {
				// Frontera superior
				pos_vol0 = pos_x_hebra;
				pos_vol1 = -1;
				normal = -1.0;
			}

			ppv0 = (front_inf ? numVolyNivel1 : pos_y_hebra+1);
			pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			q1y = d_datosVolumenes_2[pos].y;
			datos_vol2 = d_datosVolumenes_3[ppv0];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;
			area1Nivel0 = area1*ratio_ref*ratio_ref;
			if (front_inf) {
				// Frontera inferior
				pos_vol1 = -1;
			}

			pos = pos_y_hebra*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			pos = (pos_y_hebra+3)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			// Comprobamos si hay que aplicar corrección
			if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel1[pos_vol0];
				refinar_vol1 = d_refinarNivel1[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_y_hebra < 2) && (iniySubmallaCluster == 0)) || ((pos_y_hebra > numVolyNivel1-2) && ultima_hebraY_submalla) || corregir) ? true : false);
			if ((h0 > hpos) && (h1 > hpos) && (! alfa_cero)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, deltaTNivel1,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				if (front_sup) {
					aux = H0m; H0m = H1p; H1p = aux;
					aux = H0;  H0 = H1;   H1 = aux;
					aux = h0m; h0m = h1p; h1p = aux;
					aux = h0;  h0 = h1;   h1 = aux;
					aux = q0y;  q0y = q1y;   q1y = aux;
					aux = area0; area0 = area1; area1 = aux;
					aux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = aux;
				}

				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal,
					longitud, area0, area1, deltaTNivel1, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h,
					cosPhi0, cosPhi1, hpos, alfa_cero, &Fmas, &Fmenos, &flujos_cero);
			}

			if (! flujos_cero) {
				// Corrección con respecto al nivel superior
				// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
				// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
				if (front_sup) {
					if (iniyNivel1 > 0) {
						pos = iniyNivel1-1;
						pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
						if (! d_refinarNivel0[pos_vol1_nivel0]) {
							escribirCorreccionDesdeNivel1Paso1(d_correccionEtaNivel0, pos_vol1_nivel0, Fmas, deltaTNivel1, area1Nivel0);
						}
					}
				}
				else if (front_inf) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					if (pos < numVolyTotalNivel0*ratio_ref) {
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
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesComNivel1Paso1GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel1, int numVolyNivel1,
				int numVolxTotalNivel1, double deltaTNivel1, double2 *d_acumulador_1, double CFL, double epsilon_h,
				double hpos, int iniy, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	double Fmas, Fmenos;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	double H0m, H0, H1, H1p;
	double h0m, h0, h1, h1p;
	double q0y, q1y;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI_COM + threadIdx.x;
	// threadIdx.y es 0 o 1 (la altura del bloque de hebras es 2)

	if (pos_x_hebra < numVolxNivel1) {
		if ((iniy != 0) && (threadIdx.y == 0)) {
			// Arista de comunicación superior.
			pos_vol0 = -numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_x_hebra;
			longitud = d_anchoVolumenes[threadIdx.y];
			normal = 1.0;

			pos = (numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q0y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[0];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			pos = 2*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q1y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			pos = pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			pos = 3*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, deltaTNivel1,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, deltaTNivel1, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0, cosPhi1,
					hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
		else if ((! ultima_hebraY_submalla) && (threadIdx.y == 1)) {
			// Arista de comunicación inferior
			pos_vol0 = (numVolyNivel1-1)*numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_vol0 + numVolxNivel1;
			longitud = d_anchoVolumenes[numVolyNivel1];
			normal = 1.0;

			ppv = numVolyNivel1-1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0 = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q0y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = numVolyNivel1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1 = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			q1y = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = numVolyNivel1-2;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h0m = datos_vol.x;
			H0m = datos_vol.y;

			ppv = numVolyNivel1+1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			h1p = datos_vol.x;
			H1p = datos_vol.y;

			if ((h0 > hpos) && (h1 > hpos)) {
				procesarAristaHor_2s_1step(h0, h1, q0y, longitud, area0, area1, deltaTNivel1,
					d_acumulador_1, pos_vol0, pos_vol1, cosPhi0, cosPhi1);
			}
			else {
				procesarAristaHor_2s_waf_1step(h0m, h0, h1, h1p, q0y, q1y, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, deltaTNivel1, d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0, cosPhi1,
					hpos, false, &Fmas, &Fmenos, &flujos_cero);
			}
		}
	}
}

// PASO 2

__global__ void procesarAristasHorNivel1Paso2GPU(int l, int numNiveles, double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel0, int numVolxTotalNivel0, int numVolyTotalNivel0,
				int inixNivel1, int iniyNivel1, int numVolxNivel1, int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1,
				double2 *d_acumulador_1, double2 *d_acumulador_2, bool *d_refinarNivel0, bool *d_refinarNivel1,
				double2 *d_correccionNivel0_2, double2 *d_correccionNivel1_2, double CFL, double epsilon_h, double hpos,
				double cvis, int ratio_ref, int inixSubmallaSupCluster, int iniySubmallaSupCluster, int inixSubmallaCluster,
				int iniySubmallaCluster, int tipo, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double area1Nivel0, normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	int ppv0;
	TVec3 W0m, W0, W1, W1p, vaux;
	double H0m, H0, H1, H1p, Haux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < numVolxNivel1) && (pos_y_hebra <= numVolyNivel1)) {
		front_sup = ( ((pos_y_hebra == 0) && (iniySubmallaCluster == 0)) ? true : false );
		front_inf = ( ((pos_y_hebra == numVolyNivel1) && ultima_hebraY_submalla) ? true : false );

		pos_vol0 = (pos_y_hebra-1)*numVolxNivel1 + pos_x_hebra;
		pos_vol1 = pos_vol0 + numVolxNivel1;
		longitud = d_anchoVolumenes[pos_y_hebra];
		normal = 1.0;

		ppv0 = (front_sup ? 1 : pos_y_hebra);
		pos = (pos_y_hebra+1)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0];
		area0 = datos_vol2.x;
		cosPhi0 = datos_vol2.y;
		if (front_sup) {
			// Frontera superior
			pos_vol0 = pos_x_hebra;
			pos_vol1 = -1;
			normal = -1.0;
		}

		ppv0 = (front_inf ? numVolyNivel1 : pos_y_hebra+1);
		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		datos_vol2 = d_datosVolumenes_3[ppv0];
		area1 = datos_vol2.x;
		cosPhi1 = datos_vol2.y;
		area1Nivel0 = area1*ratio_ref*ratio_ref;
		if (front_inf) {
			// Frontera inferior
			pos_vol1 = -1;
		}

		pos = pos_y_hebra*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W0m.x = datos_vol.x;
		H0m = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W0m.y = datos_vol.x;
		W0m.z = datos_vol.y;

		pos = (pos_y_hebra+3)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenes_1[pos];
		W1p.x = datos_vol.x;
		H1p = datos_vol.y;
		datos_vol = d_datosVolumenes_2[pos];
		W1p.y = datos_vol.x;
		W1p.z = datos_vol.y;

		// Comprobamos si hay que aplicar corrección
		if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
			refinar_vol0 = d_refinarNivel1[pos_vol0];
			refinar_vol1 = d_refinarNivel1[pos_vol1];
			if ((! refinar_vol0) && refinar_vol1)
				corregir = 1;
			else if (refinar_vol0 && (! refinar_vol1))
				corregir = 2;
		}

		alfa_cero = ( (((pos_y_hebra < 2) && (iniySubmallaCluster == 0)) || ((pos_y_hebra > numVolyNivel1-2) && ultima_hebraY_submalla) || corregir) ? true : false);
		if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
			procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, deltaTNivel1, d_acumulador_1,
				d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
		}
		else {
			if (front_sup) {
				// Frontera superior.
				// Intercambiamos W0m por W1p, y W0 por W1
				v_copy3(&W0m, &vaux); v_copy3(&W1p, &W0m); v_copy3(&vaux, &W1p);
				v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
				Haux = H0m; H0m = H1p; H1p = Haux;
				Haux = H0;  H0 = H1;   H1 = Haux;
				Haux = area0; area0 = area1; area1 = Haux;
				Haux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = Haux;
			}

			procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
				area0, area1, deltaTNivel1, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
				cosPhi0, cosPhi1, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
		}

		if (! flujos_cero) {
			// Corrección con respecto al nivel superior
			// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
			// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
			if (front_sup) {
				if (iniyNivel1 > 0) {
					pos = iniyNivel1-1;
					pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
					if (! d_refinarNivel0[pos_vol1_nivel0]) {
						escribirCorreccionDesdeNivel1Paso2(d_correccionNivel0_2, pos_vol1_nivel0, &Fmas2, deltaTNivel1, area1Nivel0);
					}
				}
			}
			else if (front_inf) {
				pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
				if (pos < numVolyTotalNivel0*ratio_ref) {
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

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesNoComNivel1Paso2GPU(int l, int numNiveles, double2 *d_datosVolumenes_1,
				double2 *d_datosVolumenes_2, double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel0,
				int numVolxTotalNivel0, int numVolyTotalNivel0, int inixNivel1, int iniyNivel1, int numVolxNivel1,
				int numVolyNivel1, int numVolxTotalNivel1, double deltaTNivel1, double2 *d_acumulador_1, double2 *d_acumulador_2,
				bool *d_refinarNivel0, bool *d_refinarNivel1, double2 *d_correccionNivel0_2, double2 *d_correccionNivel1_2,
				double CFL, double epsilon_h, double hpos, double cvis, int ratio_ref, int inixSubmallaSupCluster,
				int iniySubmallaSupCluster, int inixSubmallaCluster, int iniySubmallaCluster, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double area1Nivel0, normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	int pos_vol1_nivel0;
	int ppv0;
	TVec3 W0m, W0, W1, W1p, vaux;
	double H0m, H0, H1, H1p, Haux;
	bool front_sup, front_inf;
	bool alfa_cero;
	bool refinar_vol0, refinar_vol1;
	// 0 si no hay que aplicar corrección, 1 si se aplica
	// a vol0 y 2 si se aplica a vol1
	int corregir = 0;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);

	if ((pos_x_hebra < numVolxNivel1) && (pos_y_hebra <= numVolyNivel1)) {
		front_sup = ( ((pos_y_hebra == 0) && (iniySubmallaCluster == 0)) ? true : false);
		front_inf = ( ((pos_y_hebra == numVolyNivel1) && ultima_hebraY_submalla) ? true : false);

		if (front_sup || front_inf || ((pos_y_hebra > 0) && (pos_y_hebra < numVolyNivel1))) {
			pos_vol0 = (pos_y_hebra-1)*numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_vol0 + numVolxNivel1;
			longitud = d_anchoVolumenes[pos_y_hebra];
			normal = 1.0;

			ppv0 = (front_sup ? 1 : pos_y_hebra);
			pos = (pos_y_hebra+1)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;
			if (front_sup) {
				// Frontera superior
				pos_vol0 = pos_x_hebra;
				pos_vol1 = -1;
				normal = -1.0;
			}

			ppv0 = (front_inf ? numVolyNivel1 : pos_y_hebra+1);
			pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;
			area1Nivel0 = area1*ratio_ref*ratio_ref;
			if (front_inf) {
				// Frontera inferior
				pos_vol1 = -1;
			}

			pos = pos_y_hebra*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			pos = (pos_y_hebra+3)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			// Comprobamos si hay que aplicar corrección
			if ((l < numNiveles-1) && (pos_vol0 >= 0) && (pos_vol1 != -1)) {
				refinar_vol0 = d_refinarNivel1[pos_vol0];
				refinar_vol1 = d_refinarNivel1[pos_vol1];
				if ((! refinar_vol0) && refinar_vol1)
					corregir = 1;
				else if (refinar_vol0 && (! refinar_vol1))
					corregir = 2;
			}

			alfa_cero = ( (((pos_y_hebra < 2) && (iniySubmallaCluster == 0)) || ((pos_y_hebra > numVolyNivel1-2) && ultima_hebraY_submalla) || corregir) ? true : false);
			if ((W0.x > hpos) && (W1.x > hpos) && (! alfa_cero)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, deltaTNivel1, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				if (front_sup) {
					// Frontera superior.
					// Intercambiamos W0m por W1p, y W0 por W1
					v_copy3(&W0m, &vaux); v_copy3(&W1p, &W0m); v_copy3(&vaux, &W1p);
					v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
					Haux = H0m; H0m = H1p; H1p = Haux;
					Haux = H0;  H0 = H1;   H1 = Haux;
					Haux = area0; area0 = area1; area1 = Haux;
					Haux = cosPhi0; cosPhi0 = cosPhi1; cosPhi1 = Haux;
				}

				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, deltaTNivel1, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h,
					cosPhi0, cosPhi1, cvis, hpos, alfa_cero, &Fmas2, &Fmenos2, &flujos_cero);
			}

			if (! flujos_cero) {
				// Corrección con respecto al nivel superior
				// Si es una arista frontera de la submalla y no se refina el volumen del nivel 0 asociado
				// a vol1 => Escribimos la corrección que hay que aplicar al volumen asociado del nivel 0
				if (front_sup) {
					if (iniyNivel1 > 0) {
						pos = iniyNivel1-1;
						pos_vol1_nivel0 = (pos/ratio_ref - iniySubmallaSupCluster)*numVolxNivel0 + ((inixNivel1+inixSubmallaCluster+pos_x_hebra)/ratio_ref - inixSubmallaSupCluster);
						if (! d_refinarNivel0[pos_vol1_nivel0]) {
							escribirCorreccionDesdeNivel1Paso2(d_correccionNivel0_2, pos_vol1_nivel0, &Fmas2, deltaTNivel1, area1Nivel0);
						}
					}
				}
				else if (front_inf) {
					pos = iniyNivel1 + iniySubmallaCluster + pos_y_hebra;
					if (pos < numVolyTotalNivel0*ratio_ref) {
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
}

// tipo debe ser 1 (primer grupo de aristas horizontales)
__global__ void procesarAristasHorParesComNivel1Paso2GPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, int numVolxNivel1, int numVolyNivel1,
				int numVolxTotalNivel1, double deltaTNivel1, double2 *d_acumulador_1, double2 *d_acumulador_2,
				double CFL, double epsilon_h, double hpos, double cvis, int iniy, bool ultima_hebraY_submalla)
{
	double2 datos_vol, datos_vol2;
	double normal;
	bool flujos_cero = true;
	TVec2 Fmas2, Fmenos2;
	double area0, area1, longitud;
	double cosPhi0, cosPhi1;
	int pos_x_hebra;
	int pos, pos_vol0, pos_vol1;
	int ppv, ppv0;
	TVec3 W0m, W0, W1, W1p;
	double H0m, H0, H1, H1p;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI_COM + threadIdx.x;
	// threadIdx.y es 0 o 1 (la altura del bloque de hebras es 2)

	if (pos_x_hebra < numVolxNivel1) {
		if ((iniy != 0) && (threadIdx.y == 0)) {
			// Arista de comunicación superior.
			pos_vol0 = -numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_x_hebra;
			longitud = d_anchoVolumenes[threadIdx.y];
			normal = 1.0;

			pos = (numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[0];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			pos = 2*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			pos = pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			pos = 3*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, deltaTNivel1, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, deltaTNivel1, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
					epsilon_h, cosPhi0, cosPhi1, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
		else if ((! ultima_hebraY_submalla) && (threadIdx.y == 1)) {
			// Arista de comunicación inferior
			pos_vol0 = (numVolyNivel1-1)*numVolxNivel1 + pos_x_hebra;
			pos_vol1 = pos_vol0 + numVolxNivel1;
			longitud = d_anchoVolumenes[numVolyNivel1];
			normal = 1.0;

			ppv = numVolyNivel1-1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0.x = datos_vol.x;
			H0 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0.y = datos_vol.x;
			W0.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area0 = datos_vol2.x;
			cosPhi0 = datos_vol2.y;

			ppv = numVolyNivel1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1.x = datos_vol.x;
			H1 = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1.y = datos_vol.x;
			W1.z = datos_vol.y;
			datos_vol2 = d_datosVolumenes_3[ppv0+1];
			area1 = datos_vol2.x;
			cosPhi1 = datos_vol2.y;

			ppv = numVolyNivel1-2;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W0m.x = datos_vol.x;
			H0m = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W0m.y = datos_vol.x;
			W0m.z = datos_vol.y;

			ppv = numVolyNivel1+1;
			ppv0 = ppv;
			pos = (ppv0+2)*(numVolxNivel1+4) + pos_x_hebra+2;
			datos_vol = d_datosVolumenes_1[pos];
			W1p.x = datos_vol.x;
			H1p = datos_vol.y;
			datos_vol = d_datosVolumenes_2[pos];
			W1p.y = datos_vol.x;
			W1p.z = datos_vol.y;

			if ((W0.x > hpos) && (W1.x > hpos)) {
				procesarAristaHor_2s_2step(&W0, &W1, H0, H1, longitud, area0, area1, deltaTNivel1, d_acumulador_1,
					d_acumulador_2, pos_vol0, pos_vol1, CFL, epsilon_h, cosPhi0, cosPhi1, cvis, hpos);
			}
			else {
				procesarAristaHor_2s_waf_2step(&W0m, &W0, &W1, &W1p, H0m, H0, H1, H1p, normal, longitud,
					area0, area1, deltaTNivel1, d_acumulador_1, d_acumulador_2, pos_vol0, pos_vol1, CFL,
					epsilon_h, cosPhi0, cosPhi1, cvis, hpos, false, &Fmas2, &Fmenos2, &flujos_cero);
			}
		}
	}
}

#endif
