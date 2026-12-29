// CLASS_GEMV
//
// z = beta*y + alpha*A^T*x
// Everything outside of the operands is NaN: the rows of A above and below the m x n sub-matrix (also in
// the padding of the panels), the columns after it, and the entries after the end of x and y; so any use
// of these entries shows up in the result.
// The result vector is copied into a column of D, with a few guard entries that must stay untouched.


#define GEMV_GUARD 8

static int gemv_m, gemv_n;

static void gemv_set_nan(int size, void *ptr)
	{
	memset(ptr, 0xff, size);
	}

void call_routines(struct RoutineArgs *args)
	{
	int ii, jj;
	int m = args->m;
	int n = args->n;
	int ai = args->ai;
	int aj = args->aj;
	int lenx = m+GEMV_GUARD;
	int lenz = n+GEMV_GUARD;

	struct MAT sA;
	struct VEC sx, sy, sz, rz;
	ALLOCATE_MAT(ai+m, aj+n, &sA);
	ALLOCATE_VEC(lenx, &sx);
	ALLOCATE_VEC(lenz, &sy);
	ALLOCATE_VEC(lenz, &sz);
	ALLOCATE_VEC(lenz, &rz);
	gemv_set_nan(sA.memsize, sA.mem);
	gemv_set_nan(sx.memsize, sx.mem);
	gemv_set_nan(sy.memsize, sy.mem);
	for(jj=0; jj<n; jj++)
		for(ii=0; ii<m; ii++)
			BLASFEO_MATEL(&sA, ai+ii, aj+jj) = 1.0+0.5*ii-0.25*jj;
	for(ii=0; ii<m; ii++)
		VECEL(&sx, ii) = 1.0+0.25*ii;
	for(jj=0; jj<n; jj++)
		VECEL(&sy, jj) = 2.0+0.5*jj;
	for(jj=0; jj<lenz; jj++)
		VECEL(&sz, jj) = VECEL(&rz, jj) = -1.0; // guard value

	// routine call
	//
	BLASFEO(ROUTINE)(m, n, args->alpha, &sA, ai, aj, &sx, 0, args->beta, &sy, 0, &sz, 0);
	BLASFEO(REF(ROUTINE))(m, n, args->alpha, &sA, ai, aj, &sx, 0, args->beta, &sy, 0, &rz, 0);

	// result and guard entries into the first column of D
	for(jj=0; jj<lenz; jj++)
		{
		BLASFEO_MATEL(args->sD, args->di+jj, args->dj) = VECEL(&sz, jj);
		BLASFEO_MATEL(args->rD, args->di+jj, args->dj) = VECEL(&rz, jj);
		}
	gemv_m = m;
	gemv_n = n;
	args->m = lenz;
	args->n = 1;

	FREE_MAT(&sA);
	FREE_VEC(&sx);
	FREE_VEC(&sy);
	FREE_VEC(&sz);
	FREE_VEC(&rz);
	}



void print_routine(struct RoutineArgs *args)
	{
	printf("blasfeo_%s(%d, %d, %f, A, %d, %d, x, 0, %f, y, 0, z, 0);\n", string(ROUTINE), gemv_m, gemv_n, args->alpha, args->ai, args->aj, args->beta);
	printf("(rows %d to %d of the compared column are guard entries that must stay at -1)\n", gemv_n, gemv_n+GEMV_GUARD-1);
	}



void print_routine_matrices(struct RoutineArgs *args)
	{
	printf("\nPrint z:\n");
	blasfeo_print_xmat_debug(args->m, 1, args->sD, args->di, args->dj, 0, 0, 0, "HP");
	blasfeo_print_xmat_debug(args->m, 1, args->rD, args->di, args->dj, 0, 0, 0, "REF");
	}



void set_test_args(struct TestArgs *targs)
	{
	// all the combinations of the kernel sizes in n, and of the edge cases in m
	targs->ni0 = 1;
	targs->nis = 20;
	targs->nj0 = 1;
	targs->njs = 26;

	// row offsets of A, multiple of the panel size included
	targs->ais = 9;
	targs->xjs = 2;

	// alpha = 1.0, 0.0, 0.0001
	targs->alphas = 3;
	}
